"""Problem registry for library benchmarks."""

from torch import Tensor

from ..problem.engineering import RE_PROBLEMS
from ..problem.federated import FMOL_PROBLEMS, FederatedProblem
from ..problem.scuc import SCUC_PROBLEMS, UC_PROBLEMS, BenchmarkUCProblem, SCUCProblem
from ..problem.many_objective import ManyObjective
from ..problem.normalization import NormalizedSynthetic
from ..problem.stch_set import STCH_PROBLEMS
from ..problem.synthetic import SYNTHETIC_PROBLEMS
from ..problem.synthetic.distribution import MOKL
from ..problem.synthetic.ml_problem import LinearRegreesion, MOOGaussian


# Retain the original ten-variable factory defaults for existing experiments.
_LEGACY = {
    "ZDT1",
    "ZDT2",
    "ZDT3",
    "ZDT4",
    "ZDT6",
    "VLMOP1",
    "VLMOP2",
    "DTLZ1",
    "DTLZ2",
    "DTLZ3",
    "DTLZ4",
    "MAF1",
}


def get_problem(problem_name, n_var=None, *, n_obj=None, normalize=None, k=None, seed=0, **options):
    """Construct a benchmark without initializing unrelated datasets.

    RE uses fixed reference-front normalization by default. Synthetic problems
    retain their original objectives unless normalize=True. Use k for WFG
    position variables and seed for RE91 noise (None for fresh draws).
    STCH-Set uses seed for the fixed instance and accepts model-specific
    options such as n_dim, n_center, n_hidden, sigma and protocol.
    FMOL returns a training protocol with a seeded model and client partition.
    """
    name = problem_name.upper()
    if normalize is not None and type(normalize) is not bool:
        raise TypeError("normalize must be a boolean")
    if k is not None and not name.startswith("WFG"):
        raise ValueError("k is only defined for WFG")
    if name in FMOL_PROBLEMS:
        problem = FederatedProblem(name, seed=seed, **options)
        if normalize or n_var is not None or (n_obj is not None and n_obj != problem.n_obj):
            raise ValueError("FMOL uses network parameters and fixed, unnormalized task losses")
        return problem
    if name in UC_PROBLEMS:
        if normalize or seed != 0:
            raise ValueError("UC benchmarks use raw objectives and fixed instances")
        return BenchmarkUCProblem(name, n_var=n_var, n_obj=n_obj, **options)
    if name in SCUC_PROBLEMS:
        if normalize or seed != 0:
            raise ValueError("SCUC uses raw objectives and a fixed instance")
        return SCUCProblem(name, n_var=n_var, n_obj=n_obj, **options)
    if name in STCH_PROBLEMS:
        if normalize:
            raise ValueError("STCH-Set has no reference front for normalization")
        return ManyObjective(name, n_obj=n_obj, n_var=n_var, seed=seed, **options)
    if options:
        raise TypeError(f"Unexpected options for {name}: {', '.join(options)}")
    if name != "RE91" and seed != 0:
        raise ValueError("Only RE91 and STCH-Set problems accept a nonzero seed")
    if name in RE_PROBLEMS:
        kwargs = {"seed": seed} if name == "RE91" else {}
        problem = RE_PROBLEMS[name](normalize=True if normalize is None else normalize, **kwargs)
        if n_obj is not None and n_obj != problem.n_obj:
            raise ValueError(f"{name} has {problem.n_obj} objectives")
        # Historically n_var is ignored for fixed-dimensional RE problems.
        return problem
    if name == "MANYOBJECTIVE":
        problem = ManyObjective(n_var=n_var, n_obj=5 if n_obj is None else n_obj)
    elif name in SYNTHETIC_PROBLEMS:
        if n_obj is not None and name not in ManyObjective.families:
            raise ValueError("Explicit n_obj is supported for DTLZ, MaF and WFG")
        if n_obj is not None and n_obj != 2:
            problem = ManyObjective(name, n_var=n_var, n_obj=n_obj, k=k)
        else:
            kwargs = {}
            if n_var is not None or name in _LEGACY:
                kwargs["n_var"] = 10 if n_var is None else n_var
            if n_obj is not None:
                kwargs["n_obj"] = n_obj
            if k is not None:
                kwargs["k"] = k
            problem = SYNTHETIC_PROBLEMS[name](**kwargs)
    else:
        extra = {"regression": LinearRegreesion, "moogaussian": MOOGaussian}
        if name != "MOKL" and problem_name not in extra:
            names = sorted({*FMOL_PROBLEMS, *SCUC_PROBLEMS, *UC_PROBLEMS, *SYNTHETIC_PROBLEMS, *STCH_PROBLEMS, *RE_PROBLEMS, *extra, "MOKL", "ManyObjective"})
            raise KeyError(
                f"Unknown problem {problem_name!r}. Available problems: {', '.join(names)}"
            )
        if normalize or n_obj is not None:
            raise ValueError("This problem does not support normalize=True or n_obj")
        if name == "MOKL":
            mu_arr = [Tensor([1, 2]), Tensor([2, 3])]
            sigma_arr = [Tensor([[1, 0.5], [0.5, 1]]), Tensor([[1, 0], [0, 1]])]
            return MOKL(mu_arr, sigma_arr)
        return extra[problem_name]()
    return NormalizedSynthetic(problem) if normalize else problem
