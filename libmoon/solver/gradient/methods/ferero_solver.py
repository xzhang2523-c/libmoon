"""Deterministic FERERO, Chen et al. (NeurIPS 2024), Algorithm 1, Eq. (2.1)."""

import math
from numbers import Real

from libmoon._optional import cp
import numpy as np
import torch


def _constraints(pair, m):
    if pair is None:
        return np.empty((0, m)), np.empty(0)
    matrix, target = (np.asarray(v, dtype=float) for v in pair)
    matrix, target = np.atleast_2d(matrix), np.atleast_1d(target)
    if (matrix.ndim != 2 or matrix.shape[1] != m or target.shape != (len(matrix),)
            or not np.isfinite(matrix).all() or not np.isfinite(target).all()):
        raise ValueError("Expected finite constraint matrix (rows, n_obj) and target (rows,)")
    return matrix, target


class FEREROSolver:
    """Solve the preference-guided quadratic subproblem for each decision.

    A defines the relative order on objectives. Pass (B, b) for absolute
    constraints B @ F <= b or B @ F == b. Optional preference rows add
    equalities making F parallel to each assigned ray. Use positive losses
    satisfying A @ F >= 0. Step bounds respect any finite problem box.
    """

    def __init__(self, problem, prefs=None, *, A=None, inequalities=None, equalities=None,
                 c_g=1.0, c_h=1.0, step_size=0.1, n_epoch=100):
        self.problem = problem
        m = problem.n_obj
        if m < 2 or type(n_epoch) is not int or n_epoch < 1:
            raise ValueError("Require at least two objectives and a positive integer n_epoch")
        for v in (step_size, c_g, c_h):
            if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or v <= 0:
                raise ValueError("step_size, c_g and c_h must be finite and positive")
        self.step_size, self.n_epoch = step_size, n_epoch
        self.c_g, self.c_h = c_g, c_h
        self.A = np.eye(m) if A is None else np.asarray(A, dtype=float)
        if (self.A.ndim != 2 or not len(self.A) or self.A.shape[1] != m
                or not np.isfinite(self.A).all() or not self.A.any(axis=1).all()):
            raise ValueError("Expected a finite ordering matrix A with nonzero rows and n_obj columns")
        self.g = _constraints(inequalities, m)
        self.h = _constraints(equalities, m)
        if isinstance(prefs, torch.Tensor):
            prefs = prefs.detach().cpu().numpy()
        self.prefs = None if prefs is None else np.atleast_2d(np.asarray(prefs, dtype=float))
        if self.prefs is not None and (self.prefs.ndim != 2 or self.prefs.shape[1] != m
                or not np.isfinite(self.prefs).all() or (self.prefs < 0).any()
                or not self.prefs.any(axis=1).all()):
            raise ValueError("Expected nonnegative, nonzero preference rows of length n_obj")

    def _equalities(self, idx):
        b, target = self.h
        if self.prefs is None:
            return b, target
        # An orthonormal basis of the ray's orthogonal complement gives
        # m-1 independent equations, including for rays with zero entries.
        normal = np.linalg.svd(self.prefs[idx:idx+1], full_matrices=True)[2][1:]
        return np.vstack((b, normal)), np.r_[target, np.zeros(len(normal))]

    def _direction(self, f, jac, idx, x, bounds):
        scores = self.A @ f
        if (scores < -1e-10).any():
            raise ValueError("FERERO needs nonnegative transformed objectives A @ F")
        scores = np.maximum(scores, 0)
        d = cp.Variable(len(x))
        c = cp.Variable()
        # An all-zero transformed loss is already minimal. A zero upper
        # bound keeps the constraints meaningful if a correction is needed.
        if scores.sum() == 0:
            constraints = [c == 0, (self.A @ jac) @ d <= 0]
        else:
            constraints = [(self.A @ jac) @ d <= (scores / scores.sum()) * c]
        g, bg = self.g
        h, bh = self._equalities(idx)
        if len(g):
            constraints.append((g @ jac) @ d <= -self.c_g * (g @ f - bg))
        if len(h):
            constraints.append((h @ jac) @ d == -self.c_h * (h @ f - bh))
        if bounds is not None:
            lower, upper = bounds
            constraints += [d >= (lower - x) / self.step_size, d <= (upper - x) / self.step_size]
        qp = cp.Problem(cp.Minimize(c + 0.5 * cp.sum_squares(d)), constraints)
        qp.solve(solver=cp.CLARABEL)
        if qp.status != cp.OPTIMAL or d.value is None or not np.isfinite(d.value).all():
            raise RuntimeError(f"FERERO subproblem for row {idx} failed: {qp.status}")
        return d.value

    def solve(self, x_init):
        """Run projected feasible steps and return matching decisions and objectives."""
        x = torch.as_tensor(x_init).detach().clone()
        if (x.ndim != 2 or not len(x) or x.shape[1] != self.problem.n_var
                or not x.is_floating_point() or not torch.isfinite(x).all()):
            raise ValueError("Expected a finite floating matrix (K, n_var)")
        if self.prefs is not None and len(self.prefs) != len(x):
            raise ValueError("Supply one preference per decision")
        bounds = None
        if hasattr(self.problem, "lbound"):
            bounds = tuple(np.broadcast_to(np.asarray(b, dtype=float), (x.shape[1],))
                           for b in (self.problem.lbound, self.problem.ubound))
            if not np.isfinite(bounds).all() or (bounds[0] > bounds[1]).any():
                raise ValueError("Expected finite ordered bounds")
        history = []
        for _ in range(self.n_epoch):
            x.requires_grad_(True)
            y = self.problem.evaluate(x)
            if y.shape != (len(x), self.problem.n_obj) or not torch.isfinite(y).all():
                raise ValueError("Invalid objective matrix")
            # Benchmark rows are independent, so one reverse pass per
            # objective gives its gradient at every decision.
            jac = torch.stack([torch.autograd.grad(col.sum(), x, retain_graph=True)[0]
                               for col in y.unbind(1)], dim=1)
            if not torch.isfinite(jac).all():
                raise FloatingPointError("Non-finite FERERO Jacobian")
            history.append(y.detach().cpu().numpy().copy())
            j_np, x_np = jac.detach().cpu().numpy(), x.detach().cpu().numpy()
            steps = np.stack([self._direction(f, j_np[i], i, x_np[i], bounds)
                              for i, f in enumerate(history[-1])])
            updated = x_np + self.step_size * steps
            if bounds is not None:
                updated = np.clip(updated, *bounds)
            x = torch.as_tensor(updated, device=x.device, dtype=x.dtype)
        with torch.no_grad():
            y = self.problem.evaluate(x)
        if not torch.isfinite(y).all() or not torch.isfinite(x).all():
            raise FloatingPointError("Non-finite FERERO result")
        return {"x": x.cpu().numpy(), "y": y.cpu().numpy(),
                "y_history": np.stack(history), "n_iter": self.n_epoch}
