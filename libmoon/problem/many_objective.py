"""Scalable many-objective problems and their family-specific fronts."""

from .synthetic import SCALABLE_PROBLEMS
from .synthetic.mop import BaseMOP


class ManyObjective(BaseMOP):
    """Choose a DTLZ, MaF or WFG problem with three or more objectives."""

    families = SCALABLE_PROBLEMS

    def __init__(self, name="DTLZ2", *, n_obj=5, n_var=None, k=None):
        if not isinstance(name, str) or name.upper() not in self.families:
            raise ValueError(f"Choose a many-objective family from {tuple(self.families)}")
        self.problem_name = name.upper()
        if type(n_obj) is not int or n_obj < 3:
            raise ValueError("ManyObjective requires an integer n_obj >= 3")
        if k is not None and not self.problem_name.startswith("WFG"):
            raise ValueError("k is only defined for WFG")
        if n_var is None and self.problem_name in ("DTLZ1", "DTLZ2", "DTLZ3", "DTLZ4", "MAF1"):
            n_var = n_obj + (4 if self.problem_name == "DTLZ1" else 9)
        kwargs = {} if k is None else {"k": k}
        self.base = self.families[self.problem_name](n_var=n_var, n_obj=n_obj, **kwargs)
        super().__init__(self.base.n_var, n_obj, self.base.lbound, self.base.ubound)

    def __getattr__(self, name):
        # Forward problem-specific attributes such as k, gradient_lbound and repair.
        if name == "base":
            raise AttributeError(name)
        return getattr(self.base, name)

    def _evaluate_numpy(self, x):
        return self.base.evaluate(x)

    def _evaluate_torch(self, x):
        return self.base.evaluate(x)

    def get_pf(self, n_points=100, *, seed=0):
        if type(n_points) is not int or n_points < self.n_obj:
            raise ValueError("n_points must be an integer >= n_obj")
        return self.base.get_pf(n_points, seed=seed)
