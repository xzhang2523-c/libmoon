"""Scalable synthetic many-objective benchmarks and their analytical fronts."""

import numpy as np

from .synthetic.dtlz import DTLZ1, DTLZ2, DTLZ3, DTLZ4
from .synthetic.maf import MAF1
from .synthetic.mop import BaseMOP


class ManyObjective(BaseMOP):
    """Choose a problem family, objective count and optional decision dimension.

    Defaults use five distance variables for DTLZ1 and ten for the other
    families. Passing n_var explicitly overrides the distance dimension.
    Both NumPy and differentiable PyTorch inputs use the native evaluators.
    """

    families = {cls.__name__: cls for cls in (DTLZ1, DTLZ2, DTLZ3, DTLZ4, MAF1)}

    def __init__(self, name="DTLZ2", *, n_obj=5, n_var=None):
        if not isinstance(name, str) or name.upper() not in self.families:
            raise ValueError(f"Choose a many-objective family from {tuple(self.families)}")
        self.problem_name = name.upper()
        if type(n_obj) is not int or n_obj < 3:
            raise ValueError("ManyObjective requires an integer n_obj >= 3")
        if n_var is None:
            n_var = n_obj + (4 if self.problem_name == "DTLZ1" else 9)
        self.base = self.families[self.problem_name](n_var=n_var, n_obj=n_obj)
        super().__init__(n_var, n_obj, self.base.lbound, self.base.ubound)

    def _evaluate_numpy(self, x):
        return self.base.evaluate(x)

    def _evaluate_torch(self, x):
        return self.base.evaluate(x)

    def get_pf(self, n_points=100, *, seed=0):
        """Include the m extreme points, then sample the exact objective front."""
        if type(n_points) is not int or n_points < self.n_obj:
            raise ValueError("n_points must be an integer >= n_obj")
        m = self.n_obj
        rng = np.random.default_rng(seed)
        if self.problem_name in ("DTLZ1", "MAF1"):
            u = np.vstack((np.eye(m), rng.dirichlet(np.ones(m), n_points - m)))
            return 0.5 * u if self.problem_name == "DTLZ1" else 1 - u
        u = np.abs(rng.standard_normal((n_points - m, m)))
        return np.vstack((np.eye(m), u / np.linalg.norm(u, axis=1, keepdims=True)))
