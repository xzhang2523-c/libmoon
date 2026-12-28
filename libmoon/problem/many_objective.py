"""Scalable many-objective benchmarks and STCH-Set loss functions."""

from .stch_set import STCH_PROBLEMS
from .synthetic import SCALABLE_PROBLEMS
from .synthetic.mop import BaseMOP


class ManyObjective(BaseMOP):
    """Choose a DTLZ, MaF, WFG or STCH-Set problem with three or more objectives."""

    families = {**SCALABLE_PROBLEMS, **STCH_PROBLEMS}

    def __init__(self, name="DTLZ2", *, n_obj=None, n_var=None, k=None, **options):
        if not isinstance(name, str) or name.upper() not in self.families:
            raise ValueError(f"Choose a many-objective family from {tuple(self.families)}")
        self.problem_name = name.upper()
        if k is not None and not self.problem_name.startswith("WFG"):
            raise ValueError("k is only defined for WFG")
        if self.problem_name in STCH_PROBLEMS:
            # Retain the upstream defaults of 128 or 1000 objectives.
            if n_obj is not None:
                options["n_obj"] = n_obj
            self.base = STCH_PROBLEMS[self.problem_name](n_var=n_var, **options)
            super().__init__(self.base.n_var, self.base.n_obj)
            return
        if options:
            raise TypeError(f"Unexpected options for {name}: {', '.join(options)}")
        if n_obj is None:
            n_obj = 5
        if type(n_obj) is not int or n_obj < 3:
            raise ValueError("ManyObjective requires an integer n_obj >= 3")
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

    def evaluate(self, x):
        return self.base.evaluate(x)

    def get_pf(self, n_points=100, *, seed=0):
        if self.problem_name in STCH_PROBLEMS:
            return self.base.get_pf(n_points, seed=seed)
        if type(n_points) is not int or n_points < self.n_obj:
            raise ValueError("n_points must be an integer >= n_obj")
        return self.base.get_pf(n_points, seed=seed)
