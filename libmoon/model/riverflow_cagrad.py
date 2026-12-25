"""RF1 CAGrad dual conditioning; original image CAGrad stays unchanged.

The dual objective is multiplied by one positive constant, preserving its
minimizer. Gram/dual arithmetic uses float64, with an analytic derivative and
an explicit simplex dual-gap check. Model gradients and returned direction
retain the input dtype. Source formula: CAGrad dc3d481, nyuv2/utils.py (MIT).
"""
import time

import numpy as np
from scipy.optimize import minimize
import torch

from libmoon.solver.gradient.methods.core.cagrad_core import CAGradCore


class RegressionCAGradCore(CAGradCore):
    def config(self):
        result = super().config()
        result.update(identity='cagrad_regression_scaled_dual_fp64.v2',
            optimizer='scipy_SLSQP_analytic_jacobian', ftol=1e-15,
            gram_and_dual_dtype='float64', output_dtype='input_dtype',
            objective_scaling='positive_constant_only', normalized_dual_gap_max=1e-7)
        return result

    def get_gradient(self, jacobian):
        if (not isinstance(jacobian, torch.Tensor) or jacobian.ndim != 2
                or jacobian.shape[0] != self.n_tasks or not jacobian.shape[1]
                or jacobian.dtype not in (torch.float32, torch.float64)
                or not torch.isfinite(jacobian).all()):
            raise ValueError('Expected finite shared gradients (tasks, parameters)')
        start = time.perf_counter()
        j = jacobian.detach().double()
        a = (j @ j.T).cpu().numpy()
        initial = np.full(self.n_tasks, 1 / self.n_tasks)
        c = float(self.alpha * np.sqrt(a.mean() + 1e-8) + 1e-8)
        # Use the initial feasible objective's natural units. A max-entry
        # scale can make the stopping criterion too coarse on this simplex.
        scale = max(float(a.mean()) + c * np.sqrt(float(a.mean()) + 1e-8), 1.)

        def objective(w):
            return float((w @ a @ initial + c * np.sqrt(w @ a @ w + 1e-8)) / scale)

        def derivative(w):
            return (a @ initial + c * (a @ w) / np.sqrt(w @ a @ w + 1e-8)) / scale

        result = minimize(objective, initial, jac=derivative, method='SLSQP',
            bounds=[(0., 1.)] * self.n_tasks,
            constraints={'type':'eq', 'fun':lambda w:1 - w.sum(), 'jac':lambda w:-np.ones_like(w)},
            options={'maxiter':100, 'ftol':1e-15})
        w = np.asarray(result.x)
        if (not result.success or not np.isfinite(w).all() or w.min() < -1e-7
                or abs(w.sum() - 1) > 1e-7):
            raise RuntimeError(f'RF1 CAGrad dual solve failed: {result.message}')
        h = derivative(w) * scale
        gap = float((w @ h - h.min()) / max(1., float(abs(h).max())))
        if gap > 1e-7 or gap < -1e-12:
            raise RuntimeError(f'RF1 CAGrad normalized dual gap failed: {gap}')
        weights = torch.as_tensor(w, dtype=torch.float64, device=j.device)
        weighted = (j * weights[:, None]).sum(0)
        direction = j.mean(0) + c / (weighted.norm() + 1e-8) * weighted
        divisor = 1 if self.rescale == 0 else 1 + self.alpha ** 2 if self.rescale == 1 else 1 + self.alpha
        direction = (self.n_tasks * direction / divisor).to(jacobian.dtype)
        if not torch.isfinite(direction).all():
            raise FloatingPointError('Nonfinite RF1 CAGrad direction')
        self.updates += 1
        self.last_diagnostics = dict(weights=w.tolist(), solver_success=True, solver_iterations=int(result.nit),
            solver_objective=float(result.fun * scale), positive_objective_scale=scale,
            normalized_dual_gap=gap, solver_seconds=time.perf_counter() - start,
            method_updates=self.updates, identity=self.config()['identity'])
        return direction
