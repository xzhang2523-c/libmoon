"""Joint Entropy Search (Tu et al., NeurIPS 2022) for bounded minimization.

Use the authors' upstream BoTorch acquisition, Pareto sampling and partitioning.
See https://github.com/benmltu/JES and https://github.com/meta-pytorch/botorch/pull/1458.
"""
import re
import time

import torch


def options(values, n_obj):
    defaults = dict(num_pareto_samples=8, num_pareto_points=8, pop_size=1024,
                    num_restarts=5, raw_samples=128, maxiter=100, estimation_type="LB")
    if values is not None:
        if not isinstance(values, dict) or values.keys() - defaults.keys():
            raise ValueError("Unknown JES options")
        defaults.update(values)
    for key, value in defaults.items():
        if key == "estimation_type":
            if value not in ("LB", "LB2"):
                raise ValueError("JES estimation_type must be LB or LB2")
        elif type(value) is not int or value < 1:
            raise ValueError(f"JES {key} must be a positive integer")
    if defaults["num_restarts"] > defaults["raw_samples"]:
        raise ValueError("JES raw_samples must cover num_restarts")
    if defaults["num_pareto_points"] > defaults["pop_size"]:
        raise ValueError("JES num_pareto_points cannot exceed pop_size")
    _acquisition_class()
    return defaults


def _acquisition_class():
    try:
        from botorch.acquisition.multi_objective.joint_entropy_search import (
            qLowerBoundMultiObjectiveJointEntropySearch,
        )
    except ImportError as exc:
        raise ImportError("JES requires BoTorch. Install libmoon[mobo].") from exc
    return qLowerBoundMultiObjectiveJointEntropySearch


def _sample_fronts(model, bounds, opts):
    from botorch.acquisition.multi_objective.utils import sample_optimal_points

    # BoTorch stacks the same number of pairs per draw. A sampled front may
    # be smaller. Replay the same paths and Sobol pools with a smaller cap,
    # without rejecting draws or padding the front with dominated points.
    count = opts["num_pareto_points"]
    rng = torch.get_rng_state()
    while True:
        try:
            return sample_optimal_points(
                model=model, bounds=bounds, num_samples=opts["num_pareto_samples"],
                num_points=count, maximize=True,
                optimizer_kwargs={"pop_size": opts["pop_size"], "max_tries": 1},
            )
        except RuntimeError as exc:
            match = re.fullmatch(r"Only found (\d+) optimal points instead of \d+\.", str(exc))
            if not match or not 0 < int(match[1]) < count:
                raise
            count = int(match[1])
            torch.set_rng_state(rng)


def propose(unit_x, observations, count, opts):
    """Fit independent GPs and optimize the BoTorch JES lower bound jointly."""
    from botorch.acquisition.multi_objective.utils import compute_sample_box_decomposition
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.optim import optimize_acqf
    from botorch.utils.transforms import standardize
    from gpytorch.mlls import ExactMarginalLogLikelihood

    start = time.perf_counter()
    x = torch.as_tensor(unit_x, dtype=torch.double)
    # Work entirely in standardized maximization units, including fantasy data.
    y = standardize(-torch.as_tensor(observations, dtype=torch.double))
    model = SingleTaskGP(x, y)
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    fit_seconds = time.perf_counter() - start

    bounds = torch.stack([x.new_zeros(x.shape[1]), x.new_ones(x.shape[1])])
    with torch.no_grad():
        sets, fronts = _sample_fronts(model, bounds, opts)
        cells = compute_sample_box_decomposition(pareto_fronts=fronts, maximize=True)
    jes = _acquisition_class()(
        model=model, pareto_sets=sets, pareto_fronts=fronts,
        hypercell_bounds=cells, estimation_type=opts["estimation_type"],
    )
    candidates, value = optimize_acqf(
        acq_function=jes, bounds=bounds, q=count, sequential=False,
        num_restarts=opts["num_restarts"], raw_samples=opts["raw_samples"],
        options={"maxiter": opts["maxiter"], "batch_limit": 4, "init_batch_limit": 16},
    )
    if (candidates.shape != (count, x.shape[1]) or not torch.isfinite(value).all()
            or not torch.isfinite(candidates).all() or (candidates < 0).any()
            or (candidates > 1).any()):
        raise ValueError("JES returned an invalid batch or acquisition value")
    return candidates.detach().numpy(), dict(
        fit_seconds=fit_seconds, pareto_points=sets.shape[1],
        acquisition_value=value.item(), batch_size=count,
    )
