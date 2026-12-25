"""Optional same-batch correction guard for image EPO/PMGDA PSL.

The inherited image workflow computes coefficients in generated-classifier
space and transports them through a HyperNet. A finite Adam proposal need not
decrease the correction metric after that transport. This explicitly named
execution variant checks the unchanged minibatch and shortens that proposal
when necessary. If Adam's accumulated momentum points uphill, a guarded direct
step along the same core-weighted gradient may be used. It does not change the
inherited workflow or old checkpoints.
"""
import copy
import hashlib
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from libmoon.solver.gradient.methods.pmgda_solver import constraint
from libmoon.util.ray_boundary import ray_band_state
from .multimnist_preference_workflow import MultiMNISTPreferencePSL, preference_coefficients


GUARD_VERSION = 'image_psl_same_batch_correction_guard.v2'
MAX_BACKTRACKS = 40


def _adapter_digest():
    return hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def _correction_metric(losses, ray, method):
    if method == 'pmgda':
        return constraint(losses, ray).sum()
    if method == 'epo':
        if (losses <= 0).any():
            raise ValueError('EPO correction requires strictly positive losses')
        ratios = losses / ray
        weights = ratios / ratios.sum()
        return (weights * torch.log(weights * len(weights))).sum()
    raise ValueError('EPO or PMGDA required')


class MultiMNISTGuardedPreferencePSL(MultiMNISTPreferencePSL):
    """Image PSL with an optional same-batch guard on correction steps.

    Only one condition per update is supported. For PMGDA correction or EPO
    balance steps, test the actual Adam proposal and halve its displacement
    until the original correction metric decreases on this same minibatch.
    Adam's moments are those of the proposal; the accepted parameter
    displacement is scaled. If its displacement is uphill or cannot be
    accepted, try a direct step along the same core-weighted gradient. Adam's
    moments still include that update's gradient. Other branches retain the
    original update.
    """

    def __init__(self, method, seed, **kwargs):
        if method not in ('epo', 'pmgda'):
            raise ValueError('The correction guard supports EPO or PMGDA')
        if kwargs.get('conditions_per_update', 1) != 1:
            raise ValueError('The correction guard requires one condition per update')
        super().__init__(method, seed, **kwargs)
        self.config['step_policy'] = GUARD_VERSION
        self.guard_statistics = dict(updates=0, correction_updates=0, backtracks=0, fallback_updates=0,
                                     additional_core_calls=0, additional_objective_gradient_calls=0,
                                     additional_correction_gradient_calls=0,
                                     additional_batch_forwards=0, additional_classifier_sample_forwards=0)

    def _batch_losses(self, x, y, ray):
        logits = self.target(x, self.model(ray))
        return torch.stack([F.cross_entropy(logits[k], y[:, k]) for k in range(2)])

    def train_batch(self, images, labels, *, conditions=None):
        if self.failed or self.inference_only:
            raise RuntimeError('Restore a committed training checkpoint')
        parameters = list(self.model.parameters())
        before = [p.detach().clone() for p in parameters]
        gradients_before = [None if p.grad is None else p.grad.detach().clone() for p in parameters]
        optimizer_before = copy.deepcopy(self.optimizer.state_dict())
        sampler_before = copy.deepcopy(self.condition_random.get_state())
        torch_before = torch.get_rng_state()
        cuda_before = torch.cuda.get_rng_state(self.device) if self.device.type == 'cuda' else None
        python_before = random.getstate()
        counters = (self.completed_updates, self.completed_epochs, self.sample_visits)
        diagnostics_before = copy.deepcopy(self.method_diagnostics)
        guard_before = copy.deepcopy(self.guard_statistics)
        model_mode, target_mode = self.model.training, self.target.training
        try:
            x = self._images(images)
            y = torch.as_tensor(labels, dtype=torch.long, device=self.device)
            if y.shape != (len(x), 2) or not len(x) or (y < 0).any() or (y > 9).any():
                raise ValueError('N x 2 labels in 0..9 required')
            rays = (self.sample_conditions() if conditions is None else torch.as_tensor(conditions)).to(self.device)
            if (rays.shape != (1, 2) or not torch.isfinite(rays).all() or (rays <= 0).any()
                    or not torch.allclose(rays.sum(1), torch.ones(1, device=self.device), atol=1e-6, rtol=0)):
                raise ValueError('One strictly positive simplex condition required')
            ray = rays[0]
            self.model.train(); self.target.train()
            generated = self.model(ray)
            logits = self.target(x, generated)
            losses = torch.stack([F.cross_entropy(logits[k], y[:, k]) for k in range(2)])
            alpha, core = preference_coefficients(losses, generated, ray, self.config['method'],
                                                  core_options=self._core_options)
            metric = _correction_metric(losses, ray, self.config['method'])
            h_before = float(metric.detach())
            if self.config['method'] == 'pmgda':
                h_before = ray_band_state(losses, ray, self._core_options['h_eps'], h_before)[0]
            active = (core['prediction_steps'] == 0 if self.config['method'] == 'pmgda'
                      else core.get('move') == 'bal')
            correction_grads = (torch.autograd.grad(metric, parameters, allow_unused=True)
                                if active else None)
            result = super().train_batch(images, labels, conditions=rays)
            actual_alpha = torch.as_tensor(result['coefficients'][0], dtype=alpha.dtype, device=alpha.device)
            if not torch.equal(alpha, actual_alpha):
                raise RuntimeError('Correction core changed between the guard and update')
            proposal = [p.detach().clone() for p in parameters]
            backtracks, fraction, after, trial_forwards = 0, 1., None, 0
            fallback = None
            if active:
                adam_dot = sum(float((g.double() * (p1.double() - p0.double())).sum())
                               for g, p0, p1 in zip(correction_grads, before, proposal) if g is not None)
                accepted = False
                for trial in range(MAX_BACKTRACKS + 1):
                    fraction = 2. ** (-trial)
                    if trial:
                        with torch.no_grad():
                            for p, p0, p1 in zip(parameters, before, proposal):
                                p.copy_(p0 + fraction * (p1 - p0))
                    with torch.no_grad():
                        actual_losses = self._batch_losses(x, y, ray)
                        after = float(_correction_metric(actual_losses, ray, self.config['method']))
                        if self.config['method'] == 'pmgda':
                            after = ray_band_state(actual_losses, ray, self._core_options['h_eps'], after)[0]
                    trial_forwards += 1
                    moved = any(not torch.equal(p, p0) for p, p0 in zip(parameters, before))
                    if np.isfinite(after) and moved and after < h_before:
                        backtracks = trial
                        accepted = True
                        break
                    # If even the full step fails and its local slope is uphill,
                    # shrinking it cannot make its local direction descending.
                    if trial == 0 and adam_dot >= 0:
                        break
                if not accepted:
                    # Preserve the exact coefficients already solved by the
                    # image core; the gradient was formed by the inherited
                    # weighted loss through the HyperNet, not a new objective.
                    grads = [None if p.grad is None else p.grad.detach().clone() for p in parameters]
                    gradient_dot = sum(float((g.double() * d.double()).sum())
                                       for g, d in zip(correction_grads, grads)
                                       if g is not None and d is not None)
                    if gradient_dot <= 0:
                        raise FloatingPointError('Core-weighted gradient is not a correction descent direction')
                    for trial in range(MAX_BACKTRACKS + 1):
                        fraction = 2. ** (-trial)
                        with torch.no_grad():
                            for p, p0, grad in zip(parameters, before, grads):
                                p.copy_(p0 if grad is None else p0 - self.config['learning_rate'] * fraction * grad)
                            actual_losses = self._batch_losses(x, y, ray)
                            after = float(_correction_metric(actual_losses, ray, self.config['method']))
                            if self.config['method'] == 'pmgda':
                                after = ray_band_state(actual_losses, ray, self._core_options['h_eps'], after)[0]
                        trial_forwards += 1
                        moved = any(not torch.equal(p, p0) for p, p0 in zip(parameters, before))
                        if np.isfinite(after) and moved and after < h_before:
                            backtracks += trial
                            fallback = 'core_weighted_gradient'
                            accepted = True
                            break
                    if not accepted:
                        raise FloatingPointError('Correction guard rejected every finite weighted-gradient proposal')
            self.guard_statistics['updates'] += 1
            self.guard_statistics['correction_updates'] += int(active)
            self.guard_statistics['backtracks'] += backtracks
            self.guard_statistics['fallback_updates'] += int(fallback is not None)
            self.guard_statistics['additional_core_calls'] += 1
            self.guard_statistics['additional_objective_gradient_calls'] += 2
            self.guard_statistics['additional_correction_gradient_calls'] += int(active)
            self.guard_statistics['additional_batch_forwards'] += 1 + trial_forwards
            self.guard_statistics['additional_classifier_sample_forwards'] += len(x) * (1 + trial_forwards)
            result['guard'] = dict(policy=GUARD_VERSION, active=active, core_move=core.get('move'),
                                   correction_before=h_before, correction_after=after,
                                   accepted_fraction=fraction, backtracks=backtracks,
                                   fallback=fallback,
                                   additional_core_calls=1, additional_objective_gradient_calls=2,
                                   additional_correction_gradient_calls=int(active),
                                   additional_batch_forwards=1 + trial_forwards,
                                   additional_classifier_sample_forwards=len(x) * (1 + trial_forwards),
                                   scope='same unchanged minibatch only')
            return result
        except BaseException:
            with torch.no_grad():
                for p, p0, grad in zip(parameters, before, gradients_before):
                    p.copy_(p0)
                    p.grad = None if grad is None else grad.clone()
            self.optimizer.load_state_dict(optimizer_before)
            self.condition_random.set_state(sampler_before)
            torch.set_rng_state(torch_before)
            if cuda_before is not None:
                torch.cuda.set_rng_state(cuda_before, self.device)
            random.setstate(python_before)
            self.completed_updates, self.completed_epochs, self.sample_visits = counters
            self.method_diagnostics = diagnostics_before
            self.guard_statistics = guard_before
            self.model.train(model_mode); self.target.train(target_mode)
            self.failed = True
            raise

    def state_dict(self):
        state = super().state_dict()
        state['guard_adapter'] = dict(version=GUARD_VERSION, source=_adapter_digest(),
                                      statistics=copy.deepcopy(self.guard_statistics))
        return state

    @classmethod
    def load(cls, path, *, device='cpu', inference_only=False, expected_context=None):
        state = torch.load(path, map_location='cpu', weights_only=True)
        guard = state.get('guard_adapter')
        if not isinstance(guard, dict) or guard.get('version') != GUARD_VERSION:
            raise ValueError('Guarded image PSL checkpoint required')
        if not inference_only and guard.get('source') != _adapter_digest():
            raise ValueError('Guarded image PSL execution source changed')
        out = super().load(path, device=device, inference_only=inference_only, expected_context=expected_context)
        out.guard_statistics = copy.deepcopy(guard['statistics'])
        return out
