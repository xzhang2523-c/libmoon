"""SURF for two differentiable minimization objectives (Jiang et al., 2026).

Algorithm 1, https://arxiv.org/abs/2605.20619. The optional Tchebycheff
extension follows the authors' nonconvex diagnostics with ideal point zero.
"""

import math
from numbers import Real

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

from .base_solver import GradAggSolver


def _refine_cdf(grid, cdf, weights, objectives, alpha):
    # Chords connect neighboring weights, even if a solve is inexact. Sorting
    # by objective instead would lose the correspondence to the warm starts.
    delta = np.diff(np.asarray(objectives, dtype=np.float64), axis=0)
    lengths = np.hypot(delta[:, 0], delta[:, 1])
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    if not np.isfinite(cumulative[-1]):
        raise FloatingPointError("Non-finite SURF path length")
    if cumulative[-1] == 0:
        return cdf.copy()
    estimate = PchipInterpolator(weights, cumulative / cumulative[-1])(grid)
    estimate = np.maximum.accumulate(np.clip(estimate, 0.0, 1.0))
    updated = (1 - alpha) * cdf + alpha * estimate
    updated[0], updated[-1] = 0.0, 1.0
    return updated


class SURFSolver:
    """Adapt scalarization weights to approximate equal objective-space arcs.

    The rows of x_init are warm starts for fixed quantile slots. Each round
    runs n_epoch Adam updates per slot using LibMOON's GradAggSolver.
    The returned weights produced the final points. The returned cdf is
    refined once more from these points, as in Algorithm 1.
    """

    def __init__(self, problem, *, n_rounds=10, n_epoch=100, step_size=0.01,
                 alpha=0.3, agg_name="LS", epsilon=0.0, grid_size=2001):
        if problem.n_obj != 2:
            raise ValueError("SURF requires exactly two objectives")
        for name, value in (("n_rounds", n_rounds), ("n_epoch", n_epoch), ("grid_size", grid_size)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if grid_size < 3:
            raise ValueError("grid_size must be at least 3")
        for name, value in (("step_size", step_size), ("alpha", alpha), ("epsilon", epsilon)):
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite real number")
        if step_size <= 0 or not 0 < alpha <= 1 or not 0 <= epsilon < 0.5:
            raise ValueError("Require step_size > 0, 0 < alpha <= 1 and 0 <= epsilon < 0.5")
        if agg_name not in ("LS", "Tche"):
            raise ValueError("Choose LS or Tche")
        self.problem = problem
        self.n_rounds, self.n_epoch = n_rounds, n_epoch
        self.step_size, self.alpha, self.agg_name = step_size, alpha, agg_name
        self.grid = np.linspace(epsilon, 1 - epsilon, grid_size)
        if np.any(np.diff(self.grid) <= 0):
            raise ValueError("epsilon leaves insufficient numerical resolution")

    def solve(self, x_init):
        """Return NumPy x, y, weights, round histories and the refined CDF."""
        x = torch.as_tensor(x_init)
        if (x.ndim != 2 or x.shape[0] < 2 or x.shape[1] != self.problem.n_var
                or not x.is_floating_point() or not torch.isfinite(x).all()):
            raise ValueError("Expected finite floating x_init of shape (K, n_var), K >= 2")
        quantiles = np.linspace(0.0, 1.0, len(x))
        cdf = np.linspace(0.0, 1.0, len(self.grid))
        weights_history, y_history = [], []
        for _ in range(self.n_rounds):
            w = np.interp(quantiles, cdf, self.grid)
            w[0], w[-1] = self.grid[0], self.grid[-1]
            if np.any(np.diff(w) <= 0):
                raise FloatingPointError("SURF weights collided. Increase the grid size or reduce alpha.")
            weights = np.column_stack((w, 1.0 - w))
            inner = GradAggSolver(
                self.problem, weights, agg_name=self.agg_name, step_size=self.step_size,
                n_epoch=self.n_epoch, tol=None, record_history=False,
            ).solve(x)
            x = torch.as_tensor(inner["x"], device=x.device)
            y = inner["y"]
            weights_history.append(weights)
            y_history.append(y)
            cdf = _refine_cdf(self.grid, cdf, w, y, self.alpha)
        return {
            "x": inner["x"], "y": y, "weights": weights,
            "weights_history": np.stack(weights_history), "y_history": np.stack(y_history),
            "grid": self.grid.copy(), "cdf": cdf, "n_iter": self.n_rounds * self.n_epoch,
        }
