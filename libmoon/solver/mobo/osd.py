"""MOBO-OSD (Ngo et al., NeurIPS 2025), Algorithm 1, for minimization.

See https://github.com/LamNgo1/mobo-osd and the notes in academic/black-box.md.
Only the caller evaluates the selected physical designs. This module works
entirely in the unit cube and does not depend on the true objective.
"""
from functools import lru_cache
from time import perf_counter

import numpy as np
from pymoo.indicators.hv import HV
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.util.ref_dirs import get_reference_directions
from scipy.linalg import null_space
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from .osd_gp import Matern52


def options(values, n_obj):
    defaults = dict(n_beta=20, n_points=100, n_cells=100, cell_capacity=10,
                    maxiter=100, fit_maxiter=100, delta=1.96)
    if values is not None:
        if not isinstance(values, dict) or values.keys() - defaults.keys():
            raise ValueError("Unknown MOBO-OSD options")
        defaults.update(values)
    for name, value in defaults.items():
        if name == "delta":
            if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
                raise ValueError("delta must be finite and positive")
        elif type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if min(defaults["n_beta"], defaults["n_cells"]) < n_obj:
        raise ValueError("n_beta and n_cells must each be at least n_obj")
    return defaults


def _anchors(y):
    ideal = y.min(axis=0)
    spread = y.max(axis=0) - ideal
    # The quasi-normal of Appendix A.3 is minus the sum of anchor offsets.
    normal = -spread if spread.any() else -np.ones_like(spread, dtype=float)
    return ideal + np.diag(spread), normal / np.linalg.norm(normal)


def _origins(anchors, count, rng):
    if count == len(anchors):
        return anchors
    weights = get_reference_directions("energy", len(anchors), count,
                                      seed=int(rng.integers(2**31)))
    return weights @ anchors


def _posterior(models, x):
    return np.column_stack([model.predict(x) for model in models])


def _line_model(models, x, origin, normal, delta):
    """Return -lambda, confidence slacks and their input derivatives (Eq. 2)."""
    mean, std, grad, dstd = map(np.asarray, zip(*(m.derivatives(x) for m in models)))
    t = (mean - origin) @ normal
    dt = normal @ grad
    offset = mean - origin - t * normal
    doffset = grad - np.outer(normal, dt)
    slack = np.r_[delta * std - offset, delta * std + offset]
    jac = np.vstack((delta * dstd - doffset, delta * dstd + doffset))
    return -t, -dt, slack, jac, np.linalg.norm(offset)


def _representative(scores):
    """Largest exclusive contribution in (-lambda, distance) coordinates."""
    ref = scores.max(axis=0) + .1 * np.ptp(scores, axis=0)
    hv = HV(ref_point=ref)
    total = hv(scores)
    contributions = [total - hv(np.delete(scores, i, axis=0)) for i in range(len(scores))]
    # Equal distances or identical optima can give zero contribution to all.
    return min(range(len(scores)), key=lambda i: (-contributions[i], *scores[i]))


def _solve(models, origin, normal, starts, config):
    @lru_cache(maxsize=1)
    def evaluate(key):
        return _line_model(models, np.asarray(key), origin, normal, config["delta"])

    constraint = dict(type="ineq", fun=lambda x: evaluate(tuple(x))[2],
                      jac=lambda x: evaluate(tuple(x))[3])
    trials = []
    for start in starts:
        result = minimize(lambda x: evaluate(tuple(x))[:2], start, jac=True, method="SLSQP",
                          bounds=[(0., 1.)] * len(start), constraints=constraint,
                          options={"maxiter": config["maxiter"]})
        if not np.isfinite(result.x).all():
            continue
        x = np.clip(result.x, 0., 1.)
        loss, _, slack, _, distance = evaluate(tuple(x))
        trials.append((x, loss, distance, max(0., -slack.min())))
    # A nonconvex subproblem can have no feasible restart. Do not report
    # an infeasible optimum as an intersection.
    feasible = [t for t in trials if t[3] <= 1e-6]
    if not feasible:
        return None
    index = _representative(np.array([t[1:3] for t in feasible]))
    return feasible[index][0]


def _tangents(models, x):
    """Decision part of the linearized KKT null space on the active box face."""
    d, m = len(x), len(models)
    active = (x < 1e-8) | (x > 1 - 1e-8)
    normals = np.eye(d)[active] * np.where(x[active, None] < .5, -1., 1.)
    jac = np.stack([model.derivatives(x)[2] for model in models])
    gradients = np.vstack((jac, normals))
    simplex = np.r_[np.ones(m), np.zeros(len(normals))]
    gram = gradients @ gradients.T
    initial = simplex / m
    dual = minimize(lambda a: (.5 * a @ gram @ a, gram @ a), initial, jac=True,
                    method="SLSQP", bounds=[(0., None)] * len(initial),
                    constraints=dict(type="eq", fun=lambda a: a @ simplex - 1,
                                     jac=lambda a: simplex))
    if not dual.success:
        return np.empty((d, 0))
    hessian = sum(a * model.derivatives(x, hessian=True)
                  for a, model in zip(dual.x[:m], models))
    system = np.block([[simplex[None, :], np.zeros((1, d))],
                       [np.zeros((len(normals), len(simplex))), normals],
                       [gradients.T, hessian]])
    dx = null_space(system)[-d:]
    dx[np.abs(dx) < 1e-8] = 0.
    dx = dx[:, np.linalg.norm(dx, axis=0) > 0][:, :m - 1]
    return dx / np.linalg.norm(dx) if dx.size else dx


def _patch(models, x, count, rng):
    if count == 1:
        return x[None, :]
    tangent = _tangents(models, x)
    if not tangent.size:
        return x[None, :]
    samples = [x[None, :]]
    size = 1
    for _ in range(11):
        points = x + rng.random((count, tangent.shape[1])) @ tangent.T
        valid = points[((points >= 0.) & (points <= 1.)).all(axis=1)]
        samples.append(valid)
        size += len(valid)
        if size >= count:
            break
    return np.vstack(samples)[:count]


def _cells(y, labels, origins, normal, capacity):
    """Keep largest projections per line, including observations in the ranking."""
    projected = y - np.outer(y @ normal, normal)
    lines = origins - np.outer(origins @ normal, normal)
    cell = cdist(projected, lines).argmin(axis=1)
    order = np.lexsort((-(y @ normal), cell))
    ids = cell[order]
    first = np.r_[True, ids[1:] != ids[:-1]]
    index = np.arange(len(ids))
    position = index - np.maximum.accumulate(index * first)
    return order[(position < capacity) & (labels[order] >= 0)]


def _candidates(models, x, y, config, rng):
    anchors, normal = _anchors(y)
    front = NonDominatedSorting().do(y, only_non_dominated_front=True)
    origins = _origins(anchors, config["n_beta"], rng)
    samples = [x]
    labels = [np.full(len(x), -1, dtype=int)]
    for i, origin in enumerate(origins):
        diff = y - origin
        distance = np.linalg.norm(diff - np.outer(diff @ normal, normal), axis=1)
        closest = [distance.argmin(), front[distance[front].argmin()]]
        starts = np.vstack((x[list(dict.fromkeys(closest))], rng.random((2, x.shape[1]))))
        point = _solve(models, origin, normal, starts, config)
        if point is not None:
            patch = _patch(models, point, config["n_points"], rng)
            samples.append(patch)
            labels.append(np.full(len(patch), i, dtype=int))
    points = np.vstack(samples)
    groups = np.concatenate(labels)
    values = np.vstack((y, _posterior(models, points[len(x):])))
    # Earlier observations take precedence over any duplicate proposals.
    unique = np.sort(np.unique(points, axis=0, return_index=True)[1])
    cells = _origins(anchors, config["n_cells"], rng)
    keep = unique[_cells(values[unique], groups[unique], cells, normal, config["cell_capacity"])]
    return points[keep], groups[keep], len(samples) - 1


def _hvi(observed, predicted, reference):
    """Exact improvement of each posterior mean against a fixed minimization front."""
    inside = observed[(observed < reference).all(axis=1)]
    front = inside[NonDominatedSorting().do(inside, only_non_dominated_front=True)] if len(inside) else inside
    if observed.shape[1] == 2:
        # Integrate the area not already dominated in successive x strips.
        front = front[front[:, 0].argsort()]
        right = np.r_[front[:, 0], reference[0]]
        left = np.r_[-np.inf, front[:, 0]]
        top = np.r_[reference[1], front[:, 1]]
        width = right - np.maximum(left, predicted[:, :1])
        height = top - predicted[:, 1:2]
        return (np.maximum(width, 0.) * np.maximum(height, 0.)).sum(axis=1)
    hv = HV(ref_point=reference)
    baseline = hv(front)
    gains = np.zeros(len(predicted))
    for i in np.flatnonzero((predicted < reference).all(axis=1)):
        gains[i] = max(0., hv(np.vstack((front, predicted[i]))) - baseline)
    return gains


def _select(models, fit, x, y, candidates, groups, reference, count, rng):
    """Greedy Kriging Believer with an exclusion round per exploration space."""
    unused = np.ones(len(groups), dtype=bool)
    chosen = []
    while len(chosen) < count:
        if chosen:
            models = fit(x, y)
        visits = np.bincount(groups[chosen], minlength=groups.max() + 1)[groups]
        available = np.flatnonzero(unused & (visits == visits[unused].min()))
        means = _posterior(models, candidates[available])
        gain = _hvi(y, means, reference)
        best = gain.argmax() if gain.max() > 0 else rng.integers(len(available))
        idx = available[best]
        unused[idx] = False
        chosen.append(idx)
        x = np.vstack((x, candidates[idx]))
        y = np.vstack((y, means[best]))
    return np.array(chosen)


def propose(x, y, reference, count, config, seed):
    """Generate one batch in unit coordinates without calling the true oracle."""
    rng = np.random.default_rng(seed)
    center, scale = y.mean(axis=0), y.std(axis=0)
    scale[scale < 1e-12] = 1.
    y = (y - center) / scale
    ref = (np.asarray(reference) - center) / scale
    stats = dict(fit_seconds=0., unconverged_fits=0)

    def fit(inputs, values):
        start = perf_counter()
        fitted = [Matern52(inputs, target, config["fit_maxiter"]) for target in values.T]
        stats["fit_seconds"] += perf_counter() - start
        stats["unconverged_fits"] += sum(not gp.converged for gp in fitted)
        return fitted

    models = fit(x, y)
    pool, labels, feasible = _candidates(models, x, y, config, rng)
    missing = max(0, count - len(pool))
    if missing:
        # Degenerate patches may contain only previously observed designs.
        pool = np.vstack((pool, rng.random((missing, x.shape[1]))))
        labels = np.r_[labels, config["n_beta"] + np.arange(missing)]
    chosen = _select(models, fit, x, y, pool, labels, ref, count, rng)
    stats.update(feasible_directions=feasible, candidates=len(pool) - missing,
                 fallback_points=missing, selected_patches=labels[chosen].tolist())
    return pool[chosen], stats
