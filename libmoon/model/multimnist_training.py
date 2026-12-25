"""Two-task MultiMNIST training with explicit, resumable epoch boundaries.

The MGDA identity here is the existing shared-parameter MTL path. Its weights
also multiply the private-head losses, exactly as in ``GradBaseMTLSolver``.
PCGrad instead sums projected shared gradients and keeps each head's original
task gradient. Its independent projection RNG is part of its checkpoint state.
FAMO uses a weighted log-loss and same-batch post-model loss/state update,
with a separate task-logit Adam state and no full Jacobian.
Checkpoints restore training state; they are separate from inference bundles.
"""
import hashlib
import json
import os
from pathlib import Path
import random
import uuid

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data import default_collate

from libmoon.model.lenet import MultiLeNet
from libmoon.problem.mtl.objectives import from_name
from libmoon.solver.gradient.methods.core.core_solver import MGDAUBCore
from libmoon.solver.gradient.methods.core.pcgrad_core import PCGradCore
from libmoon.solver.gradient.methods.core.famo_core import FAMOCore
from libmoon.solver.gradient.methods.core.cagrad_core import CAGradCore
from libmoon.solver.gradient.methods.core.fairgrad_core import FairGradCore
from libmoon.solver.gradient.methods.core.nash_mtl_core import NashMTLCore
from libmoon.solver.gradient.methods.core.sdmgrad_core import SDMGradCore
from libmoon.model.mtl_sampling import AuxiliaryBatchSampler
from libmoon.util.gradient import calc_gradients_mtl, evaluate_mtl_objectives, flatten_grads


def _json_value(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _cpu_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_state(item) for item in value)
    return value


class MultiMNISTTrainer:
    """Fixed author network, float32 Adam, LS, shared MGDA/PCGrad or FAMO.

    Each epoch draws one CPU ``randperm`` from ``generator``. A short final
    batch is retained. No validation data, model selection, scheduler or
    automatic recovery is built in. The optional ``on_update`` callback runs
    after every successful, finite update and receives JSON-compatible facts.
    A failed or interrupted epoch cannot be saved as a completed boundary.
    """

    def __init__(self, method, seed, device='cpu', batch_size=256, learning_rate=.001, *,
                 famo_gamma=.01, famo_w_lr=.025, famo_max_norm=1.0, model=None,
                 cagrad_alpha=.5, cagrad_rescale=1, fairgrad_alpha=1.,
                 nash_update_weights_every=1, nash_optim_niter=20, nash_numerical_policy='soc_domain_safe',
                 sdmgrad_lambda=.3, sdmgrad_niter=20, sdmgrad_core_precision='float64'):
        aliases = {'shared_mgda': 'shared_parameter_mgda_legacy',
                   'shared-mgda': 'shared_parameter_mgda_legacy',
                   'mgda': 'shared_parameter_mgda_legacy',
                   'pcgrad': 'pcgrad_shared_sum',
                   'famo': 'famo_loss_state_shared_clip', 'cagrad': 'cagrad_shared_task_scaled',
                   'fairgrad': 'fairgrad_shared_task_scaled_clip',
                   'nashmtl': 'nashmtl_weighted_private_shared_clip',
                   'nash_mtl': 'nashmtl_weighted_private_shared_clip',
                   'sdmgrad': 'sdmgrad_three_sample_independent_shared_clip'}
        self.method = aliases.get(method, method)
        if self.method not in ('ls', 'shared_parameter_mgda_legacy', 'pcgrad_shared_sum',
                               'famo_loss_state_shared_clip', 'cagrad_shared_task_scaled',
                               'fairgrad_shared_task_scaled_clip', 'nashmtl_weighted_private_shared_clip',
                               'sdmgrad_three_sample_independent_shared_clip'):
            raise ValueError('Unknown MultiMNIST method')
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError('seed must be an integer in [0, 2**32)')
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError('learning_rate must be finite and positive')
        self.seed, self.batch_size = seed, batch_size
        self.learning_rate = float(learning_rate)
        self.device = torch.device(device)
        if self.device.type not in ('cpu', 'cuda'):
            raise ValueError('Only CPU and CUDA training are supported')
        random.seed(seed)
        np.random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(seed)
        self.generator = torch.Generator(device='cpu').manual_seed(seed)
        self.model = (MultiLeNet((1, 36, 36), architecture='pmtl_2019') if model is None else model).float().to(self.device)
        if not isinstance(self.model, MultiLeNet) or self.model.input_dim != (1, 36, 36):
            raise ValueError('Expected a MultiLeNet with 36x36 grayscale input')
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.objectives = from_name(['CrossEntropyLoss', 'CrossEntropyLoss'], ['l', 'r'])
        self.core = (FAMOCore(2, self.device, famo_gamma, famo_w_lr, famo_max_norm)
                     if self.method == 'famo_loss_state_shared_clip'
                     else CAGradCore(2, alpha=cagrad_alpha, rescale=cagrad_rescale)
                     if self.method == 'cagrad_shared_task_scaled'
                     else FairGradCore(2, alpha=fairgrad_alpha)
                     if self.method == 'fairgrad_shared_task_scaled_clip'
                     else NashMTLCore(2, update_weights_every=nash_update_weights_every,
                                      optim_niter=nash_optim_niter, numerical_policy=nash_numerical_policy)
                     if self.method == 'nashmtl_weighted_private_shared_clip'
                     else SDMGradCore(2, lamda=sdmgrad_lambda, niter=sdmgrad_niter,
                                      core_precision=sdmgrad_core_precision)
                     if self.method == 'sdmgrad_three_sample_independent_shared_clip'
                     else PCGradCore(seed) if self.method == 'pcgrad_shared_sum'
                     else MGDAUBCore() if self.method != 'ls' else None)
        self.completed_epochs, self.global_updates = 0, 0
        self._at_epoch_boundary = True
        if self.method == 'sdmgrad_three_sample_independent_shared_clip':
            self.auxiliary_sampler = AuxiliaryBatchSampler(seed)

    def _config(self):
        config = dict(method=self.method, seed=self.seed, batch_size=self.batch_size,
                    learning_rate=self.learning_rate, architecture=self.model.architecture,
                    dtype='float32', input_dim=[1, 36, 36], device_type=self.device.type,
                    optimizer='Adam', betas=[.9, .999], eps=1e-8,
                    weight_decay=0., shuffle='one_cpu_randperm_per_epoch', drop_last=False)
        if self.method == 'pcgrad_shared_sum':
            config['gradient_semantics'] = 'pcgrad_shared_sum.v1'
        if self.method == 'famo_loss_state_shared_clip':
            config['gradient_semantics'] = 'famo_loss_state_shared_clip.v1'
            config['famo'] = self.core.config()
        if self.method == 'cagrad_shared_task_scaled':
            config['cagrad'] = self.core.config()
        if self.method == 'fairgrad_shared_task_scaled_clip':
            config['fairgrad'] = self.core.config()
        if self.method == 'nashmtl_weighted_private_shared_clip':
            config['nashmtl'] = self.core.config()
        if self.method == 'sdmgrad_three_sample_independent_shared_clip':
            config['sdmgrad'] = self.core.config()
            config['auxiliary_sampling'] = self.auxiliary_sampler.config()
        return config

    def train_epoch(self, dataset, *, on_update=None):
        """Train all supplied rows once; return sample-weighted task losses.

        ``batch_order_sha256`` hashes the complete permutation encoded as
        little-endian int64 values. It binds index order, not dataset contents;
        bind the dataset/protocol in checkpoint ``context`` as well.
        """
        if not self._at_epoch_boundary:
            raise RuntimeError('Restore a completed checkpoint after an interrupted epoch')
        if len(dataset) == 0:
            raise ValueError('Cannot train an empty dataset')
        if on_update is not None and not callable(on_update):
            raise TypeError('on_update must be callable')
        self._at_epoch_boundary = False
        order = torch.randperm(len(dataset), generator=self.generator)
        digest = hashlib.sha256(order.numpy().astype('<i8', copy=False).tobytes()).hexdigest()
        # A dedicated generator avoids consuming the global CPU RNG when the
        # DataLoader creates its iterator; only the explicit permutation shuffles.
        loader_generator = torch.Generator(device='cpu').manual_seed(0)
        loader = DataLoader(dataset, batch_size=self.batch_size, sampler=order.tolist(),
                            num_workers=0, drop_last=False, generator=loader_generator)
        totals = np.zeros(2, dtype=np.float64)
        samples, updates = 0, 0
        self.model.train()
        auxiliary_hashes = [hashlib.sha256(), hashlib.sha256()]
        for batch_index, batch in enumerate(loader):
            batch = {key: value.to(self.device) if isinstance(value, torch.Tensor) else value
                     for key, value in batch.items()}
            batch['data'] = batch['data'].float()
            if batch['data'].shape[1:] != (1, 36, 36) or not torch.isfinite(batch['data']).all():
                raise ValueError('Expected finite MultiMNIST images with shape (N, 1, 36, 36)')
            self.optimizer.zero_grad()
            outputs = self.model(batch['data'])
            losses = torch.stack(evaluate_mtl_objectives(outputs, batch, self.objectives))
            if not torch.isfinite(losses).all():
                raise FloatingPointError('Nonfinite MultiMNIST task loss')
            if self.method == 'famo_loss_state_shared_clip':
                self.core.backward(losses, shared_parameters=list(self.model.shared.parameters()))
            elif self.method in ('fairgrad_shared_task_scaled_clip', 'nashmtl_weighted_private_shared_clip'):
                self.core.backward(losses, list(self.model.shared.parameters()))
            elif self.method == 'sdmgrad_three_sample_independent_shared_clip':
                triplet = [losses]
                for stream in range(2):
                    indices = self.auxiliary_sampler.choose(len(dataset), len(batch['data']), stream)
                    auxiliary_hashes[stream].update(indices.astype('<i8', copy=False).tobytes())
                    auxiliary = default_collate([dataset[int(index)] for index in indices])
                    auxiliary = {key: value.to(self.device) if isinstance(value, torch.Tensor) else value
                                 for key, value in auxiliary.items()}
                    auxiliary['data'] = auxiliary['data'].float()
                    predicted = self.model(auxiliary['data'])
                    triplet.append(torch.stack(evaluate_mtl_objectives(predicted, auxiliary, self.objectives)))
                self.core.backward(torch.stack(triplet), list(self.model.shared.parameters()))
            elif self.core is None:
                alpha = losses.new_tensor([.5, .5])
            else:
                gradients = calc_gradients_mtl(batch['data'], batch, self.model,
                                               self.objectives, losses=losses)
                jacobian = torch.stack([flatten_grads(value) for value in gradients])
                if self.method in ('pcgrad_shared_sum', 'cagrad_shared_task_scaled'):
                    direction = self.core.get_gradient(jacobian)
                else:
                    alpha = self.core.get_alpha(jacobian, losses.detach(), 0).detach().to(losses)
            if self.method in ('pcgrad_shared_sum', 'cagrad_shared_task_scaled'):
                # Preserve each head's own unweighted task gradient, then replace
                # only the shared gradient with the sum of projected task rows.
                losses.sum().backward()
                offset = 0
                for name, parameter in self.model.named_parameters():
                    if name in gradients[0]:
                        size = parameter.numel()
                        parameter.grad = direction[offset:offset + size].reshape_as(parameter).clone()
                        offset += size
                if offset != direction.numel():
                    raise RuntimeError('PCGrad shared parameter layout mismatch')
            elif self.method not in ('famo_loss_state_shared_clip', 'fairgrad_shared_task_scaled_clip',
                                     'nashmtl_weighted_private_shared_clip',
                                     'sdmgrad_three_sample_independent_shared_clip'):
                if (not torch.isfinite(alpha).all() or (alpha < 0).any()
                        or abs(float(alpha.sum()) - 1.) > 1e-6):
                    raise FloatingPointError('Invalid simplex method weights')
                (alpha * losses).sum().backward()
            if any(parameter.grad is None or not torch.isfinite(parameter.grad).all()
                   for parameter in self.model.parameters()):
                raise FloatingPointError('Missing or nonfinite MultiMNIST gradient')
            self.optimizer.step()
            if self.method == 'famo_loss_state_shared_clip':
                # Same batch, updated model, training mode, no gradient graph.
                with torch.no_grad():
                    updated_outputs = self.model(batch['data'])
                    updated_losses = torch.stack(evaluate_mtl_objectives(
                        updated_outputs, batch, self.objectives))
                    self.core.update(updated_losses)
            self.global_updates += 1
            updates += 1
            if any(not torch.isfinite(parameter).all() for parameter in self.model.parameters()):
                raise FloatingPointError('Nonfinite MultiMNIST model parameter')
            count = len(batch['data'])
            task_losses = losses.detach().cpu().tolist()
            totals += np.asarray(task_losses) * count
            samples += count
            if on_update is not None:
                event = dict(global_update=self.global_updates, epoch=self.completed_epochs + 1,
                             batch_index=batch_index, sample_count=count, task_losses=task_losses,
                             device=str(next(self.model.parameters()).device))
                if self.method in ('pcgrad_shared_sum', 'cagrad_shared_task_scaled'):
                    event.update(method_identity=self.method, **self.core.last_diagnostics)
                elif self.method in ('famo_loss_state_shared_clip', 'fairgrad_shared_task_scaled_clip',
                                     'nashmtl_weighted_private_shared_clip',
                                     'sdmgrad_three_sample_independent_shared_clip'):
                    event.update(method_identity=self.method, **self.core.last_diagnostics)
                    if self.method == 'sdmgrad_three_sample_independent_shared_clip':
                        event.update(model_forwards=3, model_backwards=6,
                                     primary_sample_count=count, auxiliary_sample_count=2 * count)
                else:
                    event['alpha'] = alpha.detach().cpu().tolist()
                on_update(event)
        if samples != len(dataset):
            raise RuntimeError('Epoch did not visit every supplied row')
        self.completed_epochs += 1
        self._at_epoch_boundary = True
        result = dict(task_losses=(totals / samples).tolist(), sample_count=samples,
                    updates=updates, global_updates=self.global_updates,
                    completed_epochs=self.completed_epochs, batch_order_sha256=digest)
        if self.method == 'sdmgrad_three_sample_independent_shared_clip':
            result.update(auxiliary_sample_count=2 * samples, total_sample_count=3 * samples,
                          auxiliary_order_sha256=[value.hexdigest() for value in auxiliary_hashes],
                          model_forwards=3 * updates, task_gradient_reverse_calls=6 * updates)
        return result

    def save_checkpoint(self, path, *, context=None):
        """Save a new checkpoint atomically at an epoch boundary; never overwrite.

        Context is a JSON object supplied by the caller to bind data and frozen
        protocol identities. Checkpoints contain tensors and primitive values,
        permitting ``torch.load(weights_only=True)`` on supported Torch versions.
        """
        if not self._at_epoch_boundary:
            raise RuntimeError('Training checkpoints require a completed epoch boundary')
        context = _json_value({} if context is None else context)
        if not isinstance(context, dict):
            raise TypeError('Checkpoint context must be a JSON object')
        path = Path(path)
        if path.exists():
            raise FileExistsError(f'Refusing to replace an existing checkpoint: {path}')
        numpy_state = np.random.get_state()
        state = dict(schema='libmoon.multimnist.epoch.v1', config=self._config(), context=context,
                     completed_epochs=self.completed_epochs, global_updates=self.global_updates,
                     model_state=_cpu_state(self.model.state_dict()),
                     optimizer_state=_cpu_state(self.optimizer.state_dict()),
                     python_rng=random.getstate(),
                     numpy_rng=dict(bit_generator=numpy_state[0],
                                    keys=torch.tensor(numpy_state[1].astype(np.int64)),
                                    position=int(numpy_state[2]), has_gauss=int(numpy_state[3]),
                                    cached_gaussian=float(numpy_state[4])),
                     torch_cpu_rng=torch.get_rng_state().clone(),
                     shuffle_rng=self.generator.get_state().clone(),
                     torch_cuda_rng=([value.cpu().clone() for value in torch.cuda.get_rng_state_all()]
                                     if self.device.type == 'cuda' else []))
        if self.method in ('pcgrad_shared_sum', 'famo_loss_state_shared_clip', 'cagrad_shared_task_scaled',
                           'fairgrad_shared_task_scaled_clip', 'nashmtl_weighted_private_shared_clip',
                           'sdmgrad_three_sample_independent_shared_clip'):
            state['method_state'] = _cpu_state(self.core.state_dict())
        if self.method == 'sdmgrad_three_sample_independent_shared_clip':
            state['auxiliary_sampler'] = self.auxiliary_sampler.state_dict()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + f'.{os.getpid()}.{uuid.uuid4().hex}.tmp')
        try:
            with temporary.open('xb') as stream:
                torch.save(state, stream)
                stream.flush()
                os.fsync(stream.fileno())
            if path.exists():
                raise FileExistsError(f'Refusing to replace an existing checkpoint: {path}')
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()
        return path

    def load_checkpoint(self, path, *, expected_context=None):
        """Explicitly restore model, Adam, counters and RNG from a boundary.

        Constructor initialization happens before this call. All saved RNGs
        are restored last so that constructing a fresh instance cannot consume
        randomness from the resumed stream. Exact continuation requires the same
        device backend, software/numerical settings, data and callback behavior.
        """
        state = torch.load(Path(path), map_location='cpu', weights_only=True)
        expected_context = _json_value({} if expected_context is None else expected_context)
        if state.get('schema') != 'libmoon.multimnist.epoch.v1':
            raise ValueError('Unsupported MultiMNIST training checkpoint schema')
        if state.get('config') != self._config():
            raise ValueError('Checkpoint training configuration mismatch')
        if state.get('context') != expected_context:
            raise ValueError('Checkpoint context mismatch')
        if self.method in ('pcgrad_shared_sum', 'famo_loss_state_shared_clip', 'cagrad_shared_task_scaled',
                           'fairgrad_shared_task_scaled_clip', 'nashmtl_weighted_private_shared_clip',
                           'sdmgrad_three_sample_independent_shared_clip'):
            self.core.load_state_dict(state.get('method_state'))
        if self.method == 'sdmgrad_three_sample_independent_shared_clip':
            self.auxiliary_sampler.load_state_dict(state['auxiliary_sampler'])
        for name in ('completed_epochs', 'global_updates'):
            if isinstance(state.get(name), bool) or not isinstance(state.get(name), int) or state[name] < 0:
                raise ValueError('Invalid checkpoint counters')
        if self.device.type == 'cuda' and len(state['torch_cuda_rng']) != torch.cuda.device_count():
            raise ValueError('Checkpoint CUDA device count mismatch')
        self.model.load_state_dict(state['model_state'], strict=True)
        self.optimizer.load_state_dict(state['optimizer_state'])
        self.completed_epochs = state['completed_epochs']
        self.global_updates = state['global_updates']
        if self.method == 'cagrad_shared_task_scaled' and self.core.updates != self.global_updates:
            raise ValueError('CAGrad count mismatch')
        if self.method in ('fairgrad_shared_task_scaled_clip', 'nashmtl_weighted_private_shared_clip',
                           'sdmgrad_three_sample_independent_shared_clip') and self.core.updates != self.global_updates:
            raise ValueError('Method count mismatch')
        random.setstate(state['python_rng'])
        rng = state['numpy_rng']
        np.random.set_state((rng['bit_generator'], rng['keys'].numpy().astype(np.uint32),
                             rng['position'], rng['has_gauss'], rng['cached_gaussian']))
        torch.set_rng_state(state['torch_cpu_rng'])
        self.generator.set_state(state['shuffle_rng'])
        if self.device.type == 'cuda':
            torch.cuda.set_rng_state_all(state['torch_cuda_rng'])
        self._at_epoch_boundary = True
        return dict(completed_epochs=self.completed_epochs, global_updates=self.global_updates,
                    context=state['context'])
