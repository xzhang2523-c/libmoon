"""Multi-Objective Coverage BO (Maus et al., NeurIPS 2025), in loss coordinates.

https://github.com/nataliemaus/mocobo
A cover minimizes the sum of column minima. The acquisition does not use HV.
"""
import numpy as np
from scipy.linalg import cho_solve, cholesky
from scipy.spatial.distance import cdist

from .posterior import Posterior, options as checked_options, sobol


def options(values, n_obj):
    cfg = checked_options(values, k=1, candidates=500, samples=1, fit_maxiter=80)
    if cfg["k"] >= n_obj:
        raise ValueError("MOCOBO requires k < number of objectives")
    return cfg


def greedy_cover(y, k):
    """Return distinct row indices and the loss of the greedy k-cover (Alg. 1)."""
    y = np.asarray(y, dtype=float)
    if y.ndim != 2 or type(k) is not int or not 1 <= k <= len(y) or not np.isfinite(y).all():
        raise ValueError("Expected finite objectives and 1 <= k <= number of rows")
    chosen = []
    best = np.full(y.shape[1], np.inf)
    for _ in range(k):
        losses = np.minimum(best, y).sum(axis=1)
        losses[chosen] = np.inf
        i = int(losses.argmin())
        chosen.append(i)
        best = np.minimum(best, y[i])
    return chosen, float(best.sum())


def _eci(y, draws, k, loss):
    """Monte Carlo expected coverage improvement for each candidate."""
    if k == 1:
        return np.maximum(loss - draws.sum(axis=-1), 0.).mean(axis=0)
    scores = np.zeros(draws.shape[1])
    for sample in draws:
        for i, outcome in enumerate(sample):
            selected, new_loss = greedy_cover(np.vstack((outcome, y)), k)
            if 0 in selected:
                scores[i] += max(loss - new_loss, 0.)
    return scores / len(draws)


def _draw(model, pool, samples, rng):
    """Joint latent draws preserve correlations between nearby candidates."""
    draws = []
    for gp in model.models:
        cross = gp._kernel(pool)
        cov = gp._kernel(pool, pool)
        cov -= cross @ cho_solve(gp.factor, cross.T)
        cov.flat[::len(pool) + 1] += 1e-9 * max(gp.signal, 1.)
        factor = cholesky(cov, lower=True)
        noise = rng.standard_normal((samples, len(pool))) @ factor.T
        draws.append(gp.mean + cross @ gp.weights + noise)
    return model.center + model.scale * np.stack(draws, axis=-1)


def incumbent(y, k, previous):
    """Best greedy cover seen so far, including the most recent evaluations."""
    cover, loss = greedy_cover(y, k)
    if previous is not None and loss >= previous["loss"]:
        cover, loss = previous["cover"], previous["loss"]
    return {"indices": cover, "loss": loss}


def _regions(y, k, previous):
    """Credit only regions whose new observation helped improve the cover."""
    best = incumbent(y, k, previous)
    cover, loss = best["indices"], best["loss"]
    regions = [dict(length=.8, successes=0, failures=0) for _ in range(k)]
    if previous is not None:
        old = previous["cover"]
        improved = loss < previous["loss"]
        # Preserve region labels for incumbents retained across greedy updates.
        newcomers = iter(i for i in cover if i not in old)
        cover = [i if i in cover else next(newcomers) for i in old]
        start = previous["start"]
        winners = {previous["origins"][i - start] for i in cover if i >= start}
        for j, saved in enumerate(previous["regions"]):
            if j not in previous["origins"]:
                regions[j] = saved.copy()
                continue
            success = improved and j in winners
            good = saved["successes"] + 1 if success else 0
            bad = 0 if success else saved["failures"] + 1
            length = saved["length"]
            if good == 10:
                length, good = min(1.6, 2 * length), 0
            if bad == 32:
                length, bad = length / 2, 0
            if length < .5**7:
                length = .8
            regions[j] = dict(length=length, successes=good, failures=bad)
    return cover, loss, regions


def _pool(center, length, n, rng):
    d = len(center)
    low = np.maximum(0., center - length / 2)
    high = np.minimum(1., center + length / 2)
    points = low + sobol(n, d, rng) * (high - low)
    if d > 20:
        mask = rng.random((n, d)) < 20 / d
        empty = np.flatnonzero(~mask.any(axis=1))
        mask[empty, rng.integers(d, size=len(empty))] = True
        points = np.where(mask, points, center)
    return points


def propose(x, y, count, cfg, seed, previous):
    rng = np.random.default_rng(seed)
    k = cfg["k"]
    cover, loss, regions = _regions(y, k, previous)
    model = Posterior(x, y, cfg["fit_maxiter"])
    selected, origins = [], []
    for j, (index, region) in enumerate(zip(cover, regions)):
        q = count // k + int(j < count % k)
        if not q:
            continue
        pool = _pool(x[index], region["length"], max(cfg["candidates"], 2*q), rng)
        known = np.vstack([x, *selected])
        pool = pool[cdist(pool, known).min(axis=1) > 1e-10]
        if len(pool) < q:
            raise ValueError("Increase MOCOBO candidates to obtain enough distinct points")
        samples = _draw(model, pool, cfg["samples"], rng)
        scores = _eci(y, samples, k, loss)
        # Randomize ties (notably when all sampled gains are zero).
        top = np.lexsort((rng.random(len(pool)), -scores))[:q]
        selected.append(pool[top])
        origins.extend([j] * q)
    return np.vstack(selected), dict(**model.stats, cover=cover, loss=loss,
                                     regions=regions, origins=origins)
