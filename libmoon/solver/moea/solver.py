"""In-memory evolutionary search for LibMOON box-constrained problems."""

import numpy as np

from .backend import MOEA_METHODS, canonical_method


def solve_moea(problem, method, *, budget=300, population_size=15, seed=0,
               reference=None, initial_design=None, reference_partitions=None,
               ref_points=None, constraints=None, backend="pymoo"):
    """Minimize a vector-valued LibMOON problem with an exact evaluation cap.

    backend="pymoo" calls pymoo. backend="libmoon" selects independent native
    search, non-dominated sorting and hypervolume routines.
    The budget includes the initial population. An optional initial_design is in
    the unit cube. Returned decisions use the original bounds. The reported
    front uses all evaluated rows, including a partially evaluated final batch.
    ref_points gives K aspiration points for R-NSGA-II/III, independent of the
    reporting HV reference. C-TAEA accepts constraints(x) <= 0 as an N x C
    array in physical coordinates. Binary problems use two-point crossover
    and bit-flip mutation, except GDE3 which requires continuous variables.
    Continuous box-only runs also support replay through run_value_only.
    """
    from libmoon.solver.value_only_ea import (
        _backend_version, _configuration, _front_from_observations, _search,
    )
    from libmoon.util.constant import get_hv_ref

    method = canonical_method(method)
    if method not in MOEA_METHODS:
        raise ValueError(f"Choose one of {MOEA_METHODS}")
    n_cons = getattr(problem, "n_cons", 0)
    if constraints is not None or n_cons:
        if method != "ctaea" or not callable(constraints):
            raise ValueError("Only box bounds are supported unless C-TAEA receives a constraints callback")
        n_cons = n_cons or 1
        if isinstance(n_cons, bool) or not isinstance(n_cons, (int, np.integer)) or n_cons < 1:
            raise ValueError("n_cons must be a positive integer for C-TAEA constraints")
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
    config = _configuration(name, bounds, problem.n_obj, reference, method, seed, budget,
                            population_size, reference_partitions, initial_design, None, None, ref_points, backend)
    _backend_version(backend)
    config["n_cons"] = n_cons
    if getattr(problem, "encoding", None) == "binary":
        config["binary"] = True
        bits = np.asarray(config["initial_unit_design"])
        if initial_design is not None and not np.isin(bits, [0, 1]).all():
            raise ValueError("Binary initial designs must contain only 0 and 1")
        config["initial_unit_design"] = (bits >= 0.5).tolist()
    search = _search(config)
    x = np.empty((budget, problem.n_var))
    y = np.empty((budget, problem.n_obj))
    g = np.empty((budget, n_cons)) if n_cons else None
    done = 0
    while done < budget:
        proposed = search.ask()
        count = min(len(proposed), budget - done)
        batch = slice(done, done + count)
        x[batch] = bounds[0] + proposed[:count] * (bounds[1] - bounds[0])
        values = np.asarray(problem.evaluate(x[batch].copy()), dtype=np.float64)
        if values.shape != (count, problem.n_obj) or not np.isfinite(values).all():
            raise ValueError("Expected one finite objective vector per decision")
        y[batch] = values
        if g is not None:
            violations = np.asarray(constraints(x[batch].copy()), dtype=np.float64)
            if violations.ndim == 1:
                violations = violations[:, None]
            if violations.shape != (count, n_cons) or not np.isfinite(violations).all():
                raise ValueError("Expected finite constraints with shape (batch_size, n_cons)")
            g[batch] = violations
        if count == len(proposed):
            search.tell(y[batch], None if g is None else g[batch])
        done += count

    result = dict(backend=backend, method=method, seed=seed, point_evaluations=done,
                  evaluated_x=x, evaluated_y=y, reference=np.asarray(config["reference"]))
    if g is not None:
        feasible = (g <= 0).all(axis=1)
        result.update(evaluated_g=g, feasible=feasible)
        x, y = x[feasible], y[feasible]
        if not len(x):
            return dict(result, x=x, y=y, hypervolume=0.0)
    front = _front_from_observations(config, x, y)
    return dict(result, x=np.asarray(front["physical_x"]), y=np.asarray(front["objective_vectors"]),
                hypervolume=front["hypervolume"])
