"""In-memory evolutionary search for LibMOON box-constrained problems."""

import numpy as np

from .backend import MOEA_METHODS, canonical_method


def solve_moea(problem, method, *, budget=300, population_size=15, seed=0,
               reference=None, initial_design=None, reference_partitions=None):
    """Minimize a vector-valued LibMOON problem with an exact evaluation cap.

    The budget includes the initial population. An optional initial_design is in
    the unit cube. Returned decisions use the original bounds. The reported
    front uses all evaluated rows, including a partially evaluated final batch.
    Binary problems use two-point crossover and bit-flip mutation. For
    continuous problems, run_value_only also supports durable replay.
    """
    from libmoon.solver.value_only_ea import (
        _AskTell, _backend_version, _configuration, _front_from_observations,
    )
    from libmoon.util.constant import get_hv_ref

    method = canonical_method(method)
    if method not in MOEA_METHODS:
        raise ValueError(f"Choose one of {MOEA_METHODS}")
    if getattr(problem, "n_cons", 0):
        raise ValueError("Only box bounds are supported")
    name = getattr(problem, "problem_name", None) or type(problem).__name__
    if reference is None:
        if getattr(problem, "normalize", False):
            reference = np.full(problem.n_obj, 1.2)
        elif hasattr(problem, "nadir") and hasattr(problem, "ideal"):
            reference = problem.nadir + .2 * (problem.nadir - problem.ideal)
        elif name.startswith("WFG") or name in {"ZDT5", "DTLZ7", "MAF4", "MAF5", "MAF7",
                                               "MAF8", "MAF9", "MAF10", "MAF11", "MAF12"}:
            from libmoon.problem.normalization import synthetic_limits

            ideal, nadir = synthetic_limits(problem)
            reference = nadir + .2 * (nadir - ideal)
        else:
            reference = get_hv_ref(name, problem.n_obj)
    bounds = np.asarray([problem.lbound, problem.ubound], dtype=np.float64)
    if bounds.shape != (2, problem.n_var):
        raise ValueError("Expected one lower and upper bound per variable")
    _backend_version()
    config = _configuration(name, bounds, problem.n_obj, reference, method, seed, budget,
                            population_size, reference_partitions, initial_design, None, None)
    if getattr(problem, "encoding", None) == "binary":
        config["binary"] = True
        bits = np.asarray(config["initial_unit_design"])
        if initial_design is not None and not np.isin(bits, [0, 1]).all():
            raise ValueError("Binary initial designs must contain only 0 and 1")
        config["initial_unit_design"] = (bits >= 0.5).tolist()
    backend = _AskTell(config)
    x = np.empty((budget, problem.n_var))
    y = np.empty((budget, problem.n_obj))
    done = 0
    while done < budget:
        proposed = backend.ask()
        count = min(len(proposed), budget - done)
        batch = slice(done, done + count)
        x[batch] = bounds[0] + proposed[:count] * (bounds[1] - bounds[0])
        values = np.asarray(problem.evaluate(x[batch].copy()), dtype=np.float64)
        if values.shape != (count, problem.n_obj) or not np.isfinite(values).all():
            raise ValueError("Expected one finite objective vector per decision")
        y[batch] = values
        if count == len(proposed):
            backend.tell(y[batch])
        done += count

    front = _front_from_observations(config, x, y)
    return dict(method=method, seed=seed, point_evaluations=done,
                x=np.asarray(front["physical_x"]), y=np.asarray(front["objective_vectors"]),
                evaluated_x=x, evaluated_y=y, hypervolume=front["hypervolume"],
                reference=np.asarray(front["reference"]))
