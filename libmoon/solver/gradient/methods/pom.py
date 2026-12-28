"""Probability of Matching on a finite candidate pool (Li et al., ICML 2026)."""

from itertools import combinations
from math import comb

import numpy as np


def select_pom(samples, batch_size, *, observed=None, reference=None, greedy=False):
    """Select distinct pool indices using empirical POM-CDF or POM-H.

    samples has shape (posterior draws, candidates, objectives), minimized.
    observed rows are fixed competitors. A reference point selects HV coverage.
    Exact enumeration is for small pools. greedy=True builds a batch sequentially.
    """
    draws = np.asarray(samples, dtype=float)
    if draws.ndim != 3 or not draws.size or draws.shape[-1] < 2 or not np.isfinite(draws).all():
        raise ValueError("Expected finite posterior samples (S,N,M) with M >= 2")
    s, n, m = draws.shape
    if type(batch_size) is not int or not 1 <= batch_size <= n:
        raise ValueError("batch_size must be between one and the pool size")
    if not greedy and comb(n, batch_size) > 100000:
        raise ValueError("Too many batches for enumeration, use greedy=True")
    existing = np.empty((0, m)) if observed is None else np.asarray(observed, dtype=float)
    if existing.ndim != 2 or existing.shape[1] != m or not np.isfinite(existing).all():
        raise ValueError("Invalid observation matrix")
    if reference is not None:
        from pymoo.indicators.hv import HV
        ref = np.asarray(reference, dtype=float)
        if ref.shape != (m,) or not np.isfinite(ref).all():
            raise ValueError("Invalid hypervolume reference point")
        hv = HV(ref_point=ref)
        initial = hv(existing) if len(existing) else 0.0

    # Eq. 8. Each draw represents one realization of the entire finite domain.
    probabilities = np.zeros(n)
    coverage = []
    for draw in draws:
        all_y = np.vstack([draw, existing])
        for i, point in enumerate(draw):
            dominates = (all_y <= point).all(1) & (all_y < point).any(1)
            probabilities[i] += not dominates.any()
        if reference is None:
            # Store the covered design indices as packed bits for cheap unions.
            coverage.append([int.from_bytes(np.packbits((point <= draw).all(1)), "little")
                             for point in draw])
    probabilities /= s

    def score(indices):
        optimality = probabilities[list(indices)].prod()
        if reference is None:
            total = 0
            for masks in coverage:
                union = 0
                for i in indices:
                    union |= masks[i]
                total += union.bit_count()
            fraction = total / (s * n)
        else:
            fraction = np.mean([max(0.0, hv(np.vstack([existing, y[list(indices)]])) - initial)
                                for y in draws])
        return optimality * fraction

    if greedy:
        selected = ()
        for _ in range(batch_size):
            selected = max((selected + (i,) for i in range(n) if i not in selected), key=score)
    else:
        selected = max(combinations(range(n), batch_size), key=score)
    return np.array(selected, dtype=int)


def pom_gaussian_samples(mean, std, observed, *, draws=128, seed=0):
    """Approximate independent Gaussian posteriors by box centroids (Sec. 3.2).

    Cut objective space at the observed front values. Retain all cells,
    including dominated outcomes, to preserve their probability mass in the
    matching estimate. Use select_pom with the same observed matrix. Direct
    posterior draws are preferable for correlated models or large grids.
    """
    from scipy.special import ndtr

    mean, std, observed = (np.asarray(a, dtype=float) for a in (mean, std, observed))
    if (mean.ndim != 2 or not mean.size or mean.shape[1] < 2 or mean.shape != std.shape
            or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any()):
        raise ValueError("Expected finite mean and positive std arrays of shape (N,M)")
    if (observed.ndim != 2 or observed.shape[1] != mean.shape[1] or not len(observed)
            or not np.isfinite(observed).all() or type(draws) is not int or draws < 1):
        raise ValueError("Expected finite observations and a positive integer draw count")
    front = np.array([v for v in observed if not (
        (observed <= v).all(1) & (observed < v).any(1)).any()])
    rng = np.random.default_rng(seed)
    samples = np.empty((draws, *mean.shape))
    # Independent coordinates allow sampling one interval at a time, without
    # enumerating the Cartesian product of all interval boundaries.
    for j, col in enumerate(front.T):
        cuts = np.r_[-np.inf, np.unique(col), np.inf]
        for i, (mu, sigma) in enumerate(zip(mean[:, j], std[:, j])):
            z = (cuts - mu) / sigma
            cdf = ndtr(z)
            mass = np.diff(cdf)
            slots = np.searchsorted(cdf, rng.random(draws), side="right") - 1
            density = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
            samples[:, i, j] = mu + sigma * (density[slots] - density[slots+1]) / mass[slots]
    return samples
