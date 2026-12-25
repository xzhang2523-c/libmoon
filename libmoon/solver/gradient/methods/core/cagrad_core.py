"""CAGrad author supervised rule with task-summed shared/private transport.

Adapted from Cranial-XIX/CAGrad, dc3d48152b6196945cfd56144879b9d42353b095,
nyuv2/utils.py. Copyright (c) 2022 Bo Liu, MIT; see third_party/CAGrad-LICENSE.txt.
Rows of J are raw shared-parameter task gradients. No private-head projection,
clipping or gradient normalization is performed. The supervised author adapter
multiplies its mean direction by the task count to match summed private losses.
"""
import time

import numpy as np
from scipy.optimize import minimize
import torch


class CAGradCore:
    def __init__(self, n_tasks, *, alpha=0.5, rescale=1):
        if isinstance(n_tasks, bool) or not isinstance(n_tasks, int) or n_tasks < 2:
            raise ValueError('CAGrad requires at least two tasks')
        if not np.isfinite(alpha) or not 0 <= alpha < 1:
            raise ValueError('CAGrad alpha must be finite in [0, 1)')
        if isinstance(rescale, bool) or rescale not in (0, 1, 2):
            raise ValueError('CAGrad rescale must be 0, 1 or 2')
        self.n_tasks, self.alpha, self.rescale = n_tasks, float(alpha), int(rescale)
        self.updates = 0
        self.last_diagnostics = None

    def config(self):
        return dict(identity='cagrad_shared_task_scaled.v1', n_tasks=self.n_tasks,
                    alpha=self.alpha, rescale=self.rescale, epsilon=1e-8,
                    optimizer='scipy_SLSQP', maxiter=100, ftol=1e-6,
                    shared_scale='task_count', private_gradient='unweighted_task_loss')

    def get_gradient(self, jacobian):
        if (not isinstance(jacobian, torch.Tensor) or jacobian.ndim != 2
                or jacobian.shape[0] != self.n_tasks or jacobian.shape[1] < 1
                or jacobian.dtype not in (torch.float32, torch.float64)
                or not torch.isfinite(jacobian).all()):
            raise ValueError('Expected finite float32/float64 shared task gradients (m, p)')
        j = jacobian.detach()
        start = time.perf_counter()
        gram = (j @ j.T).cpu()
        g0_norm = (gram.mean() + 1e-8).sqrt()
        a = gram.numpy()
        initial = np.full(self.n_tasks, 1 / self.n_tasks)
        c = float(self.alpha * g0_norm + 1e-8)

        def objective(weights):
            return float(weights @ a @ initial + c * np.sqrt(weights @ a @ weights + 1e-8))

        result = minimize(objective, initial, method='SLSQP',
                          bounds=[(0., 1.)] * self.n_tasks,
                          constraints={'type': 'eq', 'fun': lambda value: 1 - value.sum()},
                          options={'maxiter': 100, 'ftol': 1e-6})
        weights = np.asarray(result.x)
        if (not result.success or not np.isfinite(weights).all()
                or weights.min() < -1e-7 or abs(weights.sum() - 1) > 1e-7):
            raise RuntimeError(f'CAGrad dual solve failed: {result.message}')
        w = torch.as_tensor(weights, dtype=j.dtype, device=j.device)
        weighted = (j * w[:, None]).sum(0)
        multiplier = c / (weighted.norm() + 1e-8)
        mean_direction = j.mean(0) + multiplier * weighted
        divisor = (1 if self.rescale == 0 else
                   1 + self.alpha ** 2 if self.rescale == 1 else 1 + self.alpha)
        direction = self.n_tasks * mean_direction / divisor
        if not torch.isfinite(direction).all():
            raise FloatingPointError('Nonfinite CAGrad direction')
        self.updates += 1
        self.last_diagnostics = dict(weights=weights.tolist(), solver_success=bool(result.success),
            solver_iterations=int(result.nit), solver_objective=float(result.fun),
            solver_seconds=time.perf_counter() - start, method_updates=self.updates,
            alpha=self.alpha, rescale=self.rescale, shared_task_scale=self.n_tasks)
        return direction

    def backward(self, losses, shared_parameters):
        shared = list(shared_parameters)
        if losses.shape != (self.n_tasks,) or not shared:
            raise ValueError('Expected one loss per task and nonempty shared parameters')
        rows = [torch.autograd.grad(value, shared, retain_graph=True) for value in losses]
        jacobian = torch.stack([torch.cat([g.detach().reshape(-1) for g in row]) for row in rows])
        direction = self.get_gradient(jacobian)
        losses.sum().backward()
        offset = 0
        for parameter in shared:
            count = parameter.numel()
            parameter.grad = direction[offset:offset + count].reshape_as(parameter).clone()
            offset += count
        return direction

    def state_dict(self):
        return dict(schema='libmoon.cagrad.v1', config=self.config(), updates=self.updates)

    def load_state_dict(self, state):
        if (not isinstance(state, dict) or state.get('schema') != 'libmoon.cagrad.v1'
                or state.get('config') != self.config()):
            raise ValueError('CAGrad checkpoint configuration mismatch')
        updates = state.get('updates')
        if isinstance(updates, bool) or not isinstance(updates, int) or updates < 0:
            raise ValueError('Invalid CAGrad update count')
        self.updates = updates
        self.last_diagnostics = None
