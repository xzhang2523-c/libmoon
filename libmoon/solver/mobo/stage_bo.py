"""STAGE-BO for minimization, Yang, Katt & Kaski (ICML 2026), Algorithm 1.

https://proceedings.mlr.press/v306/yang26af.html
See also https://github.com/YangYaohong1/STAGE-BO. For batches, pending
queries are temporarily conditioned on their posterior means.
"""
import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.optimize import minimize as evolve
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import log_ndtr

from .posterior import Posterior, options as checked_options, sobol


def options(values, n_obj):
    cfg = checked_options(values, population=64, generations=24, features=256,
                          raw_samples=256, restarts=5, maxiter=60, fit_maxiter=80)
    if cfg["population"] < 4:
        raise ValueError("STAGE-BO population must be at least 4")
    return cfg


def _sample_path(gp, features, rng):
    """Matérn-5/2 Fourier prior + Matheron correction on the training set."""
    d = gp.x.shape[1]
    frequencies = rng.normal(size=(d, features)) * np.sqrt(gp.inv[:, None])
    frequencies /= np.sqrt(rng.chisquare(5, features) / 5)
    phases = rng.uniform(0., 2 * np.pi, features)
    weights = rng.normal(size=features) * np.sqrt(2 * gp.signal / features)

    def prior(x):
        return np.cos(x @ frequencies + phases) @ weights

    noise = rng.normal(size=len(gp.x)) * np.sqrt(gp.noise)
    correction = gp.weights - cho_solve(gp.factor, prior(gp.x) + noise)
    return lambda x: gp.mean + prior(x) + gp._kernel(x) @ correction


def _front(model, cfg, rng):
    paths = [_sample_path(gp, cfg["features"], rng) for gp in model.models]

    class SampledProblem(Problem):
        def _evaluate(self, x, out, **kwargs):
            out["F"] = np.column_stack([path(x) for path in paths])

    problem = SampledProblem(n_var=model.models[0].x.shape[1], n_obj=len(paths), xl=0., xu=1.)
    result = evolve(problem, NSGA2(pop_size=cfg["population"]),
                    ("n_gen", cfg["generations"]), seed=int(rng.integers(2**31)))
    return result.X, model.center + model.scale * result.F


def _target(front, y, primary):
    """Equations 8–10. Only non-primary coordinates are constraints."""
    span = np.ptp(y, axis=0)
    span[span < 1e-12] = 1.
    gap = cdist(front / span, y / span).min(axis=1)
    mask = np.arange(y.shape[1]) != primary
    bounds = np.maximum(front[gap.argmax(), mask], y[:, mask].min(axis=0))
    valid = (y[:, mask] <= bounds).all(axis=1)
    if not valid.any():
        # With several constraints, coordinatewise clipping can still be infeasible.
        violation = np.maximum(y[:, mask] - bounds, 0.) / span[mask]
        bounds = np.maximum(bounds, y[np.linalg.norm(violation, axis=1).argmin(), mask])
        valid = (y[:, mask] <= bounds).all(axis=1)
    weights = np.full(y.shape[1], 1e-3)
    weights[primary] = 1.
    return weights, mask, bounds, (y[valid] @ weights).min()


def _log_cei(mean, std, target, gradients=None):
    """Log EI of the augmented objective + log feasibility (Eqs. 11–13)."""
    weights, mask, bounds, best = target
    sigma = np.linalg.norm(std * weights, axis=-1)
    z = (best - mean @ weights) / sigma
    log_pdf = lambda v: -.5 * v**2 - .5 * np.log(2 * np.pi)
    # log(phi(z) + z Phi(z)), avoiding underflow far below the incumbent.
    neg = np.minimum(z, 0.)
    safe = np.maximum(neg, -20.)
    ratio = np.exp(log_ndtr(safe) - log_pdf(safe))
    inv = np.minimum(neg, -20.)**-2
    # Mills expansion avoids subtracting almost equal terms for z << 0.
    factor = np.where(neg < -20, inv * (1 - 3*inv + 15*inv**2 - 105*inv**3),
                      1 + safe * ratio)
    tail = np.log(factor) + log_pdf(neg)
    pos = np.maximum(z, 0.)
    head = np.log(np.exp(log_pdf(pos)) + pos * np.exp(log_ndtr(pos)))
    log_ei = np.log(sigma) + np.where(z < 0, tail, head)
    a = (bounds - mean[..., mask]) / std[..., mask]
    score = log_ei + log_ndtr(a).sum(axis=-1)
    if gradients is None:
        return score
    dm, ds = gradients
    d_sigma = (std * weights**2) @ ds / sigma
    d_ei = (np.exp(log_pdf(z) - log_ei) * d_sigma
            - np.exp(log_ndtr(z) - log_ei) * (weights @ dm))
    da = -(dm[mask] + a[:, None] * ds[mask]) / std[mask, None]
    return score, d_ei + np.exp(log_pdf(a) - log_ndtr(a)) @ da


def _maximize(model, x, seeds, target, cfg):
    def loss(point):
        m, s, dm, ds = map(np.array, zip(*(gp.derivatives(point) for gp in model.models)))
        score, grad = _log_cei(model.center + model.scale * m, model.scale * s, target,
                               (model.scale[:, None] * dm, model.scale[:, None] * ds))
        return -score, -grad

    scores = _log_cei(*model.moments(seeds), target)
    starts = np.argsort(-scores)[:cfg["restarts"]]
    points = [minimize(loss, seeds[i], jac=True, bounds=[(0., 1.)] * x.shape[1],
                       method="L-BFGS-B", options={"maxiter": cfg["maxiter"]}).x
              for i in starts]
    candidates = np.vstack([points, seeds])
    fresh = candidates[cdist(candidates, x).min(axis=1) > 1e-9]
    return fresh[_log_cei(*model.moments(fresh), target).argmax()]


def _believe(model, point):
    """Zero residual at the pending point preserves the GP mean and reduces variance."""
    for gp in model.models:
        gp.x = np.vstack((gp.x, point))
        gp.weights = np.r_[gp.weights, 0.]
        gp.factor = cho_factor(gp._kernel(gp.x) + gp.noise * np.eye(len(gp.x)))


def propose(x, y, count, cfg, seed, iteration):
    rng = np.random.default_rng(seed)
    model = Posterior(x, y, cfg["fit_maxiter"])
    steps = []
    for j in range(count):
        decisions, front = _front(model, cfg, rng)
        primary = (iteration + j) % y.shape[1]
        target = _target(front, y, primary)
        seeds = np.vstack((decisions, sobol(cfg["raw_samples"], x.shape[1], rng)))
        point = _maximize(model, x, seeds, target, cfg)
        steps.append(dict(primary=primary, thresholds=target[2].tolist()))
        x = np.vstack((x, point))
        if j + 1 < count:
            y = np.vstack((y, model.moments(point[None])[0]))
            _believe(model, point)
    return x[-count:], dict(**model.stats, steps=steps)
