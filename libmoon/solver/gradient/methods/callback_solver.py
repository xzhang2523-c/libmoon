"""Explicit extension point for user-supplied decision gradients."""
import numpy as np
import torch

from libmoon.solver.gradient.methods.base_solver import GradBaseSolver
from libmoon.util.constant import solution_eps


class _GradientCallbackCore:
    core_name = 'GradientCallbackCore'

    def __init__(self, callback, preferences):
        self.callback = callback
        self.preferences = preferences.detach().clone()

    def get_gradient(self, jacobian, x, losses, iteration):
        # Snapshots isolate the optimizer and its autograd graph from callback edits.
        gradient = self.callback(jacobian=jacobian.detach().clone(), decisions=x.detach().clone(),
            losses=losses.detach().clone(),
            preferences=self.preferences.to(device=x.device, dtype=x.dtype).clone(), iteration=iteration)
        if not isinstance(gradient, torch.Tensor):
            raise TypeError('Gradient callback must return a torch.Tensor')
        if gradient.shape != x.shape or gradient.device != x.device or gradient.dtype != x.dtype:
            raise ValueError('Callback gradient must match decisions shape, device and dtype')
        if not torch.isfinite(gradient).all():
            raise ValueError('Callback gradient must be finite')
        return gradient.detach().clone()


class GradientCallbackSolver(GradBaseSolver):
    """Run a decision-gradient callback with Adam and the existing box projection.

    Supports independent deterministic problem rows with float32/float64 decisions
    and optional finite box bounds; no general constraints. Callback keyword inputs
    are snapshots: jacobian (K,m,n), decisions (K,n), losses/preferences (K,m),
    iteration (zero-based int). Return a gradient G (K,n), not a descent step -G.
    Adam processes G before projection; no descent or Pareto guarantee is implied.
    """
    def __init__(self, problem, preferences, callback, *, preference_meaning, hv_ref,
                 step_size=1e-3, n_epoch=500, tol=None, verbose=False, record_history=True):
        if not callable(callback):
            raise TypeError('callback must be callable')
        if not isinstance(preference_meaning, str) or not preference_meaning.strip():
            raise ValueError('Declare preference_meaning explicitly')
        if not np.isfinite(step_size) or step_size <= 0:
            raise ValueError('step_size must be finite and positive')
        if not isinstance(n_epoch, int) or isinstance(n_epoch, bool):
            raise ValueError('n_epoch must be an integer')
        if getattr(problem, 'n_cons', 0) != 0:
            raise ValueError('Only unconstrained or box-constrained problems are supported')
        prefs = torch.as_tensor(preferences)
        if (prefs.is_complex() or prefs.ndim != 2 or prefs.shape[1] != problem.n_obj or len(prefs) == 0
                or not torch.isfinite(prefs).all()):
            raise ValueError('preferences must be finite with shape (K, n_obj)')
        self.problem = problem
        self.prefs = prefs.detach().clone()
        self.preference_meaning = preference_meaning
        self.solver_name = 'GradientCallback'
        super().__init__(step_size, n_epoch, tol, _GradientCallbackCore(callback, prefs), verbose, hv_ref,
                         record_history=record_history)
        if self.hv_ref is None or self.hv_ref.shape != (problem.n_obj,) or not np.isfinite(self.hv_ref).all():
            raise ValueError('Provide an explicit finite hv_ref with shape (n_obj,)')

    def solve(self, x_init):
        if (not isinstance(x_init, torch.Tensor) or x_init.dtype not in (torch.float32, torch.float64)
                or x_init.shape != (len(self.prefs), self.problem.n_var) or not torch.isfinite(x_init).all()):
            raise ValueError('x_init must be finite float32/float64 Tensor with shape (K, n_var)')
        has_lower, has_upper = hasattr(self.problem, 'lbound'), hasattr(self.problem, 'ubound')
        if has_lower != has_upper:
            raise ValueError('Supply both lbound and ubound, or neither')
        if has_lower:
            lower = torch.as_tensor(self.problem.lbound, device=x_init.device, dtype=x_init.dtype)
            upper = torch.as_tensor(self.problem.ubound, device=x_init.device, dtype=x_init.dtype)
            if (lower.shape != (self.problem.n_var,) or upper.shape != lower.shape
                    or not torch.isfinite(lower).all() or not torch.isfinite(upper).all()
                    or (upper-lower <= 2*solution_eps).any()):
                raise ValueError('Finite box bounds must have shape (n_var,) and width > 2e-5')
            if (x_init < lower).any() or (x_init > upper).any():
                raise ValueError('Initial decisions must lie inside the box')
        result = super().solve(self.problem, x_init, self.prefs)
        result['preference_meaning'] = self.preference_meaning
        result['update_rule'] = 'Adam_then_existing_projection'
        return result
