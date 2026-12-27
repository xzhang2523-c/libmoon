"""Fixed objective scales for minimization benchmarks."""

import numpy as np
import torch

from .synthetic._shapes import dtlz_front, like
from .synthetic.mop import BaseMOP


class ObjectiveScaling:
    """Affine scaling in objective space, never estimated from the evaluation batch."""

    def _limits(self, values):
        if isinstance(values, torch.Tensor):
            if not values.is_floating_point():
                values = values.double()
        else:
            values = np.asarray(values)
            if values.dtype.kind != "f":
                values = values.astype(float)
        if not values.ndim or values.shape[-1] != self.n_obj:
            raise ValueError(f"Expected {self.n_obj} objective columns")
        lo = like(values, self.ideal)
        return values, lo, like(values, self.nadir) - lo

    def normalize_objectives(self, values):
        values, lo, span = self._limits(values)
        return (values - lo) / span

    def denormalize_objectives(self, values):
        values, lo, span = self._limits(values)
        return values * span + lo


def synthetic_limits(problem):
    """Componentwise bounds of the analytical front, independent of sample size."""
    name, m = problem.problem_name, problem.n_obj
    lo, hi = np.zeros(m), np.ones(m)
    if name == "VLMOP2":
        hi[:] = 1 - np.exp(-4)
    elif name in ("ZDT3", "ZDT5", "ZDT6"):
        # All extrema occur at the two outer endpoints of these curves.
        ends = problem.get_pf(31)[[0, -1]]
        lo, hi = ends.min(0), ends.max(0)
    elif name == "DTLZ1":
        hi[:] = 0.5
    elif name in ("DTLZ5", "DTLZ6", "MAF6", "DTLZ7", "MAF7"):
        ends = dtlz_front(int(name[-1]), 2, m, 0)
        lo, hi = ends.min(0), ends.max(0)
    elif name == "MAF2":
        count = np.minimum(m - 1, np.arange(m, 0, -1))
        lo = np.sin(np.pi / 8) ** count
        hi = np.cos(np.pi / 8) ** count
    elif name in ("MAF4", "MAF5"):
        hi = problem.scale.copy()
    elif name in ("MAF8", "MAF9"):
        hi = problem.evaluate(problem.vertices).max(0)
    elif name.startswith("WFG") or name in ("MAF10", "MAF11", "MAF12"):
        hi = problem.scales.copy()
        if name == "WFG3":
            hi = problem.get_pf(m).max(0)
    return lo, hi


class NormalizedSynthetic(ObjectiveScaling, BaseMOP):
    """Opt-in view of a standard synthetic problem, with unchanged decision bounds."""

    normalize = True

    def __init__(self, base):
        self.base = base
        super().__init__(base.n_var, base.n_obj, base.lbound, base.ubound)
        self.ideal, self.nadir = synthetic_limits(base)

    def __getattr__(self, name):
        if name == "base":
            raise AttributeError(name)
        return getattr(self.base, name)

    def evaluate(self, x):
        return self.normalize_objectives(self.base.evaluate(x))

    def get_pf(self, *args, **kwargs):
        return self.normalize_objectives(self.base.get_pf(*args, **kwargs))
