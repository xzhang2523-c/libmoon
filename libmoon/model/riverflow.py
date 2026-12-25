"""EPO's active RF1 feedforward graph and resumable all-shared training.

The eight Linear(50,10) attributes declared but unused in EPOSearch's
RegressionModel are omitted. Every parameter below participates in all eight
regression outputs; there are no private heads. Source: dbmptr/EPOSearch,
19f14dd61e1d137fe157d8abada68cba8ae04f83, mtr/model_fnn.py (MIT).
"""
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from libmoon.model.cifar100_training import METHODS, canonical_method, cpu_state, tensor_digest
from libmoon.model.cifar100_training import CIFAR100Trainer
from libmoon.model.mtl_sampling import AuxiliaryBatchSampler
from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda
from libmoon.solver.gradient.methods.core.pcgrad_core import PCGradCore
from libmoon.solver.gradient.methods.core.famo_core import FAMOCore
from libmoon.solver.gradient.methods.core.fairgrad_core import FairGradCore
from libmoon.model.riverflow_cagrad import RegressionCAGradCore
from libmoon.solver.gradient.methods.core.nash_mtl_core import NashMTLCore
from libmoon.solver.gradient.methods.core.sdmgrad_core import SDMGradCore


class RiverFlowModel(nn.Module):
    architecture = 'epo_rf1_active_fnn.v1'

    def __init__(self, n_features=64, n_tasks=8):
        super().__init__()
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (n_features, n_tasks)):
            raise ValueError('Feature and target counts must be integers')
        if n_tasks < 2 or n_features < n_tasks:
            raise ValueError('Expected at least as many features as targets')
        self.n_features, self.n_tasks = n_features, n_tasks
        self.widths = [n_features]
        while self.widths[-1] > n_tasks:
            self.widths.append(self.widths[-1] // 2)
        self.widths.append(n_tasks)
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(self.widths, self.widths[1:]))

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != self.n_features:
            raise ValueError('Expected a feature matrix matching the model')
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index < len(self.layers) - 1:
                x = torch.tanh(x)
        return x


def regression_losses(model, x, y):
    prediction = model(x)
    if prediction.shape != y.shape:
        raise ValueError('Target matrix does not match regression outputs')
    # Preserve the author's separate per-target MSE reductions.
    return torch.stack([F.mse_loss(prediction[:, i], y[:, i]) for i in range(model.n_tasks)])


class RiverFlowTrainer:
    """Eight existing method cores, SGD, complete epoch checkpoint boundaries.

    Primary rows are shuffled once per epoch and tail rows are retained. SDMGrad
    uses two additional independent subsets per update. FAMO evaluates the same
    batch after each model step. Source RF1 pixels/features are never rescaled.
    SGD 1e-4, momentum zero follows EPO's regression optimizer; this is a new
    dataset workflow, not a claim of reproducing its complete experiment.
    """
    # Reuse the established atomic, non-overwriting checkpoint writer only.
    save_checkpoint = CIFAR100Trainer.save_checkpoint

    def __init__(self, method='ls', seed=0, *, device='cpu', batch_size=256,
                 learning_rate=1e-4, model=None, nash_numerical_policy='soc_domain_safe'):
        self.method = canonical_method(method)
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError('Seed must be an integer in [0, 2**32)')
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('Batch size must be a positive integer')
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError('Learning rate must be finite and positive')
        self.seed, self.batch_size, self.learning_rate = seed, batch_size, float(learning_rate)
        self.device = torch.device(device)
        if self.device.type not in ('cpu', 'cuda'):
            raise ValueError('Only CPU/CUDA supported')
        if self.device.type == 'cuda' and self.device.index is None:
            self.device = torch.device('cuda', torch.cuda.current_device())
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(seed)
        self.model = (RiverFlowModel() if model is None else model).float().to(self.device)
        if not isinstance(self.model, RiverFlowModel):
            raise TypeError('Expected RiverFlowModel')
        self.n_tasks = self.model.n_tasks
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.learning_rate, momentum=0)
        self.core = (PCGradCore(seed) if self.method == METHODS[2] else
                     FAMOCore(self.n_tasks, self.device) if self.method == METHODS[3] else
                     FairGradCore(self.n_tasks) if self.method == METHODS[4] else
                     RegressionCAGradCore(self.n_tasks, alpha=.5, rescale=1) if self.method == METHODS[5] else
                     NashMTLCore(self.n_tasks, update_weights_every=1, optim_niter=20,
                                 numerical_policy=nash_numerical_policy)
                     if self.method == METHODS[6] else
                     SDMGradCore(self.n_tasks, lamda=.3, niter=20, core_precision='float64')
                     if self.method == METHODS[7] else None)
        self.generator = torch.Generator().manual_seed(seed)
        if self.method == METHODS[7]:
            self.auxiliary_sampler = AuxiliaryBatchSampler(seed)
        self.completed_epochs = self.global_updates = self.sample_visits = 0
        self._at_epoch_boundary = True

    def config(self):
        config = dict(method=self.method, seed=self.seed, batch_size=self.batch_size,
            learning_rate=self.learning_rate, architecture=self.model.architecture,
            n_features=self.model.n_features, n_tasks=self.n_tasks, widths=self.model.widths,
            device_type=self.device.type, dtype='float32', optimizer=dict(name='SGD', momentum=0,
            weight_decay=0, dampening=0, nesterov=False), private_parameters=0,
            gradient_semantics='all_active_parameters_shared', preprocessing='raw_float32_no_scaling',
            loss='separate_per_target_mean_squared_error', shuffle='one_cpu_randperm_per_epoch',
            drop_last=False)
        if self.core is not None and hasattr(self.core, 'config'):
            config['method_config'] = self.core.config()
        if self.method == METHODS[7]:
            config['auxiliary_sampling'] = self.auxiliary_sampler.config()
        return config

    def step(self, x, y, *, auxiliary_batches=None):
        self._at_epoch_boundary = False
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        x, y = x.to(self.device), y.to(self.device)
        losses = regression_losses(self.model, x, y)
        if not torch.isfinite(losses).all():
            raise FloatingPointError('Nonfinite task losses')
        shared = list(self.model.parameters())
        if self.method in (METHODS[4], METHODS[6]):
            self.core.backward(losses, shared)
        elif self.method == METHODS[7]:
            if auxiliary_batches is None or len(auxiliary_batches) != 2:
                raise ValueError('SDMGrad requires two independent auxiliary batches')
            triplet = [losses] + [regression_losses(self.model, a.to(self.device), b.to(self.device))
                                  for a, b in auxiliary_batches]
            self.core.backward(torch.stack(triplet), shared)
        elif self.method == METHODS[3]:
            self.core.backward(losses, shared_parameters=shared)
        else:
            if self.method == METHODS[0]:
                alpha = losses.new_full((self.n_tasks,), 1 / self.n_tasks)
            else:
                rows = [torch.autograd.grad(value, shared, retain_graph=True) for value in losses]
                jacobian = torch.stack([torch.cat([g.detach().reshape(-1) for g in row]) for row in rows])
                if self.method in (METHODS[2], METHODS[5]):
                    direction = self.core.get_gradient(jacobian)
                else:
                    alpha = solve_mgda(jacobian).detach().to(losses)
            if self.method in (METHODS[2], METHODS[5]):
                # All model parameters are shared, so the aggregated direction
                # supplies every optimizer gradient without a second backward.
                offset = 0
                for parameter in shared:
                    size = parameter.numel()
                    parameter.grad = direction[offset:offset + size].reshape_as(parameter).clone()
                    offset += size
                if offset != direction.numel():
                    raise RuntimeError('Shared parameter layout mismatch')
            else:
                if not torch.isfinite(alpha).all() or (alpha < 0).any() or abs(float(alpha.sum()) - 1) > 1e-6:
                    raise FloatingPointError('Invalid simplex weights')
                (alpha * losses).sum().backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in shared):
            raise FloatingPointError('Missing/nonfinite active gradient')
        self.optimizer.step()
        if self.method == METHODS[3]:
            with torch.no_grad():
                self.core.update(regression_losses(self.model, x, y))
        if any(not torch.isfinite(p).all() for p in shared):
            raise FloatingPointError('Nonfinite model parameter')
        self.global_updates += 1
        self.sample_visits += len(x) * (3 if self.method == METHODS[7] else 1)
        return dict(global_update=self.global_updates, task_losses=losses.detach().cpu().tolist(),
                    method=self.method, sample_count=len(x), device=str(self.device))

    def train_epoch(self, rows, *, on_update=None):
        if not self._at_epoch_boundary:
            raise RuntimeError('Restore a complete epoch after an interruption')
        if rows.x.shape[1] != self.model.n_features or rows.y.shape[1] != self.n_tasks:
            raise ValueError('Dataset dimensions differ')
        self._at_epoch_boundary = False
        order = torch.randperm(len(rows), generator=self.generator).numpy()
        digest = hashlib.sha256(rows.source_indices[order].astype('<i8').tobytes()).hexdigest()
        auxiliary = [hashlib.sha256(), hashlib.sha256()]
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        begin = time.perf_counter()
        total = np.zeros(self.n_tasks)
        for offset in range(0, len(rows), self.batch_size):
            indices = order[offset:offset + self.batch_size]
            batches = None
            if self.method == METHODS[7]:
                batches = []
                for stream in range(2):
                    selected = self.auxiliary_sampler.choose(len(rows), len(indices), stream)
                    auxiliary[stream].update(rows.source_indices[selected].astype('<i8').tobytes())
                    batches.append((rows.x[selected], rows.y[selected]))
            event = self.step(rows.x[indices], rows.y[indices], auxiliary_batches=batches)
            total += np.asarray(event['task_losses']) * len(indices)
            if on_update:
                on_update(event)
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        self.completed_epochs += 1
        self._at_epoch_boundary = True
        result = dict(epoch=self.completed_epochs, global_updates=self.global_updates,
            sample_visits=self.sample_visits, new_updates=math.ceil(len(rows) / self.batch_size),
            batch_order_sha256=digest, training_seconds=time.perf_counter() - begin,
            task_losses=(total / len(rows)).tolist(), sample_count=len(rows))
        if self.method == METHODS[7]:
            result['auxiliary_order_sha256'] = [h.hexdigest() for h in auxiliary]
        return result

    def state_dict(self, context=None):
        if not self._at_epoch_boundary:
            raise RuntimeError('Checkpoint requires a complete epoch')
        n = np.random.get_state()
        result = dict(schema='libmoon.riverflow.epoch.v1', config=self.config(),
            context=json.loads(json.dumps(context or {}, allow_nan=False)),
            completed_epochs=self.completed_epochs, global_updates=self.global_updates,
            sample_visits=self.sample_visits, model_state=cpu_state(self.model.state_dict()),
            optimizer_state=cpu_state(self.optimizer.state_dict()), primary_rng=self.generator.get_state(),
            python_rng=random.getstate(), numpy_rng=dict(bit_generator=n[0], keys=torch.tensor(n[1].astype(np.int64)),
            position=int(n[2]), has_gauss=int(n[3]), cached_gaussian=float(n[4])),
            torch_cpu_rng=torch.get_rng_state(), torch_cuda_rng=[v.cpu() for v in torch.cuda.get_rng_state_all()]
            if self.device.type == 'cuda' else [])
        if self.core is not None:
            result['method_state'] = cpu_state(self.core.state_dict())
        if self.method == METHODS[7]:
            result['auxiliary_sampler'] = self.auxiliary_sampler.state_dict()
        return result

    def load_checkpoint(self, path, *, expected_context=None):
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state.get('schema') != 'libmoon.riverflow.epoch.v1' or state.get('config') != self.config():
            raise ValueError('Checkpoint schema/config mismatch')
        if state.get('context') != (expected_context or {}):
            raise ValueError('Checkpoint context mismatch')
        if self.core is not None:
            self.core.load_state_dict(state['method_state'])
        if self.method == METHODS[7]:
            self.auxiliary_sampler.load_state_dict(state['auxiliary_sampler'])
        self.model.load_state_dict(state['model_state'], strict=True)
        self.optimizer.load_state_dict(state['optimizer_state'])
        for key in ('completed_epochs', 'global_updates', 'sample_visits'):
            if isinstance(state[key], bool) or not isinstance(state[key], int) or state[key] < 0:
                raise ValueError('Invalid checkpoint counters')
            setattr(self, key, state[key])
        if self.method in METHODS[3:] and self.core.updates != self.global_updates:
            raise ValueError('Method/model update counts differ')
        self.generator.set_state(state['primary_rng'])
        random.setstate(state['python_rng'])
        n = state['numpy_rng']
        np.random.set_state((n['bit_generator'], n['keys'].numpy().astype(np.uint32), n['position'], n['has_gauss'], n['cached_gaussian']))
        torch.set_rng_state(state['torch_cpu_rng'])
        if self.device.type == 'cuda':
            if len(state['torch_cuda_rng']) != torch.cuda.device_count():
                raise ValueError('CUDA RNG device count differs')
            torch.cuda.set_rng_state_all(state['torch_cuda_rng'])
        self._at_epoch_boundary = True
        return dict(completed_epochs=self.completed_epochs, global_updates=self.global_updates)


def evaluate_regression(model, rows, *, batch_size=256):
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError('Evaluation batch size must be positive')
    device = next(model.parameters()).device
    modes = [(m, m.training) for m in model.modules()]
    count, squared = 0, torch.zeros(model.n_tasks, dtype=torch.float64)
    try:
        model.eval()
        with torch.no_grad():
            for offset in range(0, len(rows), batch_size):
                x, y = rows.x[offset:offset + batch_size], rows.y[offset:offset + batch_size]
                predicted = model(x.to(device)).cpu().double()
                if predicted.shape != y.shape or not torch.isfinite(predicted).all():
                    raise FloatingPointError('Invalid regression prediction')
                squared += (predicted - y.double()).square().sum(0)
                count += len(x)
        return dict(count=count, MSE=(squared / count).tolist(), mean_MSE=float(squared.mean() / count))
    finally:
        for module, mode in modes:
            module.training = mode


def save_riverflow_bundle(model, path, *, metadata=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    weights = cpu_state(model.state_dict())
    torch.save(weights, path / 'weights.pt')
    document = dict(schema='libmoon.riverflow.bundle.v1', architecture=model.architecture,
        n_features=model.n_features, n_tasks=model.n_tasks, widths=model.widths,
        dtype='float32', preprocessing='raw_float32_no_scaling',
        state_sha256=tensor_digest(weights), metadata=metadata or {})
    (path / 'metadata.json').write_text(json.dumps(document, indent=2, allow_nan=False), encoding='utf-8')
    return path


def load_riverflow_bundle(path, *, device='cpu'):
    path = Path(path)
    document = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
    if document.get('schema') != 'libmoon.riverflow.bundle.v1' or document.get('architecture') != RiverFlowModel.architecture:
        raise ValueError('Unknown RiverFlow bundle schema/architecture')
    if document.get('preprocessing') != 'raw_float32_no_scaling' or document.get('dtype') != 'float32':
        raise ValueError('Unsupported regression preprocessing/dtype')
    model = RiverFlowModel(document['n_features'], document['n_tasks'])
    if document.get('widths') != model.widths:
        raise ValueError('Bundle widths differ')
    state = torch.load(path / 'weights.pt', map_location='cpu', weights_only=True)
    if tensor_digest(state) != document['state_sha256']:
        raise ValueError('Bundle state digest differs')
    if any(v.dtype != torch.float32 or not torch.isfinite(v).all() for v in state.values()):
        raise ValueError('Invalid regression weights')
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), document
