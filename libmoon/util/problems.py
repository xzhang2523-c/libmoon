from ..problem.synthetic import VLMOP1, VLMOP2, ZDT1, ZDT2, ZDT3, ZDT4, ZDT6
from ..problem.many_objective import ManyObjective
from ..problem.synthetic import MAF1
from ..problem.synthetic.distribution import MOKL
from ..problem.synthetic.dtlz import DTLZ1, DTLZ2, DTLZ3, DTLZ4
from ..problem.synthetic.re_problem import RE21, RE22, RE23, RE24, RE25, RE31, RE37, RE41, RE42
from ..problem.synthetic.ml_problem import LinearRegreesion, MOOGaussian

from torch import Tensor
import numpy as np

def get_problem(problem_name, n_var=None, *, n_obj=None):
    """Construct only the requested problem, without initializing unrelated data."""
    if problem_name == "ManyObjective":
        return ManyObjective(n_var=n_var, n_obj=5 if n_obj is None else n_obj)
    if n_obj is not None:
        name = problem_name.upper()
        if name not in ManyObjective.families:
            raise ValueError("Explicit n_obj is supported for DTLZ1–4 and MaF1")
        if n_obj == 2:
            return ManyObjective.families[name](n_var=10 if n_var is None else n_var, n_obj=n_obj)
        return ManyObjective(name, n_var=n_var, n_obj=n_obj)
    if n_var is None:
        n_var = 10
    variable_dimension = {
        cls.__name__: cls for cls in (
            ZDT1, ZDT2, ZDT3, ZDT4, ZDT6, DTLZ1, DTLZ2, DTLZ3, DTLZ4,
            VLMOP1, VLMOP2, MAF1,
        )
    }
    if problem_name in variable_dimension:
        return variable_dimension[problem_name](n_var=n_var)
    fixed_dimension = {
        cls.__name__: cls for cls in (RE21, RE22, RE23, RE24, RE25, RE31, RE37, RE41, RE42)
    }
    fixed_dimension.update(regression=LinearRegreesion, moogaussian=MOOGaussian)
    if problem_name in fixed_dimension:
        return fixed_dimension[problem_name]()
    if problem_name == 'MOKL':
        mu_arr = [Tensor([1, 2]), Tensor([2, 3])]
        sigma_arr = [Tensor([[1, 0.5], [0.5, 1]]), Tensor([[1, 0], [0, 1]])]
        return MOKL(mu_arr, sigma_arr)
    names = sorted(set(variable_dimension) | set(fixed_dimension) | {'MOKL'})
    raise KeyError(f"Unknown problem {problem_name!r}. Available problems: {', '.join(names)}")
