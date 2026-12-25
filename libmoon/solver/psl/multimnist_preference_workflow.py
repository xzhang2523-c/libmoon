"""Additional conditional-image PSL rules on the inherited generated classifier.

HV2 follows the locked hvpsl author's radial objective. EPO/PMGDA compute
their coefficients in generated classifier weight space, then differentiate
the weighted losses through the HyperNet. This is the library's decision-space
PSL contract applied to classifier parameters, not a new MORL/MTL algorithm.
"""
import copy
import random

import numpy as np
import torch
from torch.nn import functional as F

from .hv1_workflow import sample_angular_directions
from .multimnist_workflow import MultiMNISTPSL, _cpu
from .image_checkpoint_contract import effective_core_options, require_training_contract


def hv2_loss(losses, directions, ideal=(0., 0.)):
    if (not isinstance(losses, torch.Tensor) or losses.ndim != 2
            or not losses.is_floating_point() or not len(losses)
            or losses.shape[1] not in (2, 3)):
        raise ValueError('HV2 requires nonempty floating N x M losses, M=2 or 3')
    d = torch.as_tensor(directions, dtype=losses.dtype, device=losses.device)
    z = torch.as_tensor(ideal, dtype=losses.dtype, device=losses.device)
    if (d.shape != losses.shape or z.shape != (losses.shape[1],)
            or not torch.isfinite(losses).all() or not torch.isfinite(d).all()
            or not torch.isfinite(z).all() or (d <= 0).any() or (losses < z).any()):
        raise ValueError('Finite positive directions and a valid componentwise lower bound required')
    # torch.max on each complete objective vector shares gradients at ties.
    # amax preserves that author behavior; max(dim).values selects one index.
    m = losses.shape[1]
    return ((losses-z).pow(m) / d.pow(m)).amax(1).mean()


def preference_coefficients(losses, generated_weights, preference, method, *, core_options=None):
    """One core call in generated-weight decision space, no extra forward."""
    from libmoon.solver.gradient.methods.epo_solver import EPOCore
    from libmoon.solver.gradient.methods.pmgda_solver import PMGDACore
    weights = tuple(generated_weights.values())
    rows = []
    for value in losses:
        grads = torch.autograd.grad(value, weights, retain_graph=True, allow_unused=True)
        rows.append(torch.cat([(torch.zeros_like(w) if g is None else g).reshape(-1)
                               for w, g in zip(weights, grads)]))
    jacobian = torch.stack(rows).detach()
    p = torch.as_tensor(preference, dtype=losses.dtype, device=losses.device)[None]
    if p.shape != (1, len(losses)) or not torch.isfinite(p).all() or (p <= 0).any():
        raise ValueError('Strictly positive target rays required')
    options = effective_core_options(method) if core_options is None else core_options
    if method == 'epo':
        core = EPOCore(jacobian.shape[1], p, lp_scaling=options['lp_scaling'],
                       lp_time_limit_ms=options['lp_time_limit_ms'])
        if core.epo_lp_arr[0].eps != options['eps']:
            raise ValueError('Effective EPO epsilon changed')
        alpha = core.get_alpha(jacobian, losses.detach(), 0)
        lp = core.epo_lp_arr[0]
        diagnostics = dict(lp_calls=1, lp_failures=lp.failure_count,
                           lp_fallbacks=lp.fallback_count, move=lp.last_move)
    elif method == 'pmgda':
        core = PMGDACore(jacobian.shape[1], p, h_tol=options['h_eps'],
                         sigma=options['sigma'], lp_scaling=options['lp_scaling'])
        alpha = core.get_alpha(jacobian, losses.detach(), 0)
        diagnostics = dict(core.diagnostics)
    else:
        raise ValueError('EPO/PMGDA required')
    # A fresh core per sampled ray has no hidden cross-update warm state.
    return alpha.detach().to(losses), diagnostics


class MultiMNISTPreferencePSL(MultiMNISTPSL):
    """HV2 / generated-weight EPO / generated-weight PMGDA, recoverable."""

    def __init__(self, method, seed, *, ideal=(0., 0.), **kwargs):
        if method not in ('hv2', 'epo', 'pmgda'):
            raise ValueError('HV2/EPO/PMGDA required')
        super().__init__('hv1' if method == 'hv2' else 'ls', seed, **kwargs)
        z = np.asarray(ideal, dtype=float)
        if z.shape != (2,) or not np.isfinite(z).all():
            raise ValueError('Finite two-objective ideal required')
        self.config.update(method=method, ideal=z.tolist(), HV1_variant=None,
            coefficient_space='generated_classifier_all_weights' if method != 'hv2' else None,
            condition_semantics='angular_component_clip_0.01_0.99' if method == 'hv2' else 'positive_simplex_target_ray',
            core_lifetime='fresh_per_condition', weighted_loss_reduction='task_sum_condition_mean')
        self.method_diagnostics = {}
        self._bind_execution_contract()

    def sample_conditions(self):
        if self.config['method'] == 'hv2':
            return sample_angular_directions(self.condition_random, self.config['conditions_per_update'], 2)
        return super().sample_conditions()

    def train_batch(self, images, labels, *, conditions=None):
        if self.failed or self.inference_only:
            raise RuntimeError('Restore a committed training checkpoint')
        try:
            x = self._images(images)
            y = torch.as_tensor(labels, dtype=torch.long, device=self.device)
            if y.shape != (len(x), 2) or not len(x) or (y < 0).any() or (y > 9).any():
                raise ValueError('N x 2 labels in 0..9 required')
            rays = (self.sample_conditions() if conditions is None else torch.as_tensor(conditions)).to(self.device)
            if rays.ndim != 2 or rays.shape[1] != 2 or not len(rays):
                raise ValueError('Nonempty N x 2 conditions required')
            if self.config['method'] != 'hv2' and not torch.allclose(rays.sum(1), torch.ones(len(rays), device=self.device), atol=1e-6, rtol=0):
                raise ValueError('EPO/PMGDA target rays must lie on the simplex')
            self.model.train(); self.target.train(); self.optimizer.zero_grad(set_to_none=True)
            vectors, coefficients, scalar = [], [], 0.
            for ray in rays:
                generated = self.model(ray)
                logits = self.target(x, generated)
                values = torch.stack([F.cross_entropy(logits[k], y[:, k]) for k in range(2)])
                if self.config['method'] == 'hv2':
                    loss = hv2_loss(values[None], ray[None], self.config['ideal']) / len(rays)
                else:
                    alpha, diagnostics = preference_coefficients(values, generated, ray, self.config['method'],
                                                                  core_options=self._core_options)
                    coefficients.append(alpha.cpu().tolist())
                    for key, value in diagnostics.items():
                        if isinstance(value, int):
                            self.method_diagnostics[key] = self.method_diagnostics.get(key, 0) + value
                    loss = (alpha * values).sum() / len(rays)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite preference image loss')
                loss.backward(); scalar += float(loss.detach()); vectors.append(values.detach().cpu().tolist())
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.model.parameters()):
                raise FloatingPointError('Nonfinite preference image gradient')
            self.optimizer.step()
            if any(not torch.isfinite(p).all() for p in self.model.parameters()):
                raise FloatingPointError('Nonfinite preference image parameter')
        except Exception:
            self.failed = True
            raise
        self.completed_updates += 1; self.sample_visits += len(x)
        return dict(updates=self.completed_updates, loss=scalar, task_losses=vectors,
            conditions=rays.detach().cpu().tolist(), coefficients=coefficients, samples=len(x),
            classifier_sample_forwards=len(x)*len(rays), backward_calls=len(rays),
            objective_gradient_calls=0 if self.config['method'] == 'hv2' else 2*len(rays),
            method_diagnostics=copy.deepcopy(self.method_diagnostics))

    def state_dict(self):
        state = super().state_dict()
        state['schema'] = 'libmoon.multimnist_preference_psl.v2'
        state['method_diagnostics'] = copy.deepcopy(self.method_diagnostics)
        return state

    @classmethod
    def load(cls, path, *, device='cpu', inference_only=False, expected_context=None):
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state.get('schema') not in ('libmoon.multimnist_preference_psl.v1','libmoon.multimnist_preference_psl.v2'):
            raise ValueError('Unsupported preference image PSL checkpoint')
        if expected_context is not None and state.get('context') != expected_context:
            raise ValueError('Dataset/protocol context changed')
        if not inference_only and state['device_type'] != torch.device(device).type:
            raise ValueError('Training continuation requires the same device type')
        if not inference_only:
            require_training_contract(state.get('execution_contract'),state['config']['method'],device)
        c = state['config']
        keys = ['batch_size', 'learning_rate', 'conditions_per_update', 'pixel_scale', 'reference', 'ray_hidden_dim', 'target_hidden_dim', 'ideal']
        out = cls(c['method'], c['seed'], device=device, **{k:c[k] for k in keys})
        if out.config != c:
            raise ValueError('Preference image numerical configuration changed')
        out.model.load_state_dict(state['model']); out.optimizer.load_state_dict(state['optimizer'])
        out.order_generator.set_state(state['order_generator']); out.permutation = state['permutation']; out.cursor = state['cursor']
        out.completed_updates = state['updates']; out.completed_epochs = state['epochs']; out.sample_visits = state['sample_visits']
        out.method_diagnostics = copy.deepcopy(state['method_diagnostics'])
        r = state['rng']
        out.condition_random.set_state((r['numpy_name'], r['numpy_keys'].numpy().astype('uint32'), r['numpy_pos'], r['numpy_has_gauss'], r['numpy_gauss']))
        random.setstate(r['python']); torch.set_rng_state(r['torch_cpu'])
        if out.device.type == 'cuda' and not inference_only:
            torch.cuda.set_rng_state(r['torch_cuda'], out.device)
        out.inference_only = inference_only
        return out
