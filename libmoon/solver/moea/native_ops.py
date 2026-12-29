"""Array operations for the LibMOON evolutionary solvers (minimization)."""
from itertools import combinations

import numpy as np
from scipy.spatial.distance import cdist

from .backend import _partitions

EPS = 1e-12


def dominates(f):
    """Entry i,j is true iff row i Pareto-dominates row j."""
    better = np.zeros((len(f), len(f)), dtype=bool)
    for column in f.T:
        better |= column[:, None] < column
    return better & ~better.T


def ranks(f):
    dom = dominates(f)
    count = dom.sum(axis=0)
    rank = np.empty(len(f), dtype=int)
    level = 0
    while (count == 0).any():
        front = count == 0
        rank[front] = level
        count[front] = -1
        count -= dom[front].sum(axis=0)
        level += 1
    return rank


def nondominated(f):
    """Indices of the first front, without an archive-sized square matrix."""
    if not len(f):
        return np.empty(0, int)
    order = np.lexsort(f.T[::-1])
    if f.shape[1] == 2:
        values = f[order, 1]
        keep = values < np.minimum.accumulate(np.r_[np.inf, values[:-1]])
        # Keep exact ties when the input includes identical points.
        starts = np.r_[True, np.any(np.diff(f[order], axis=0), axis=1)]
        return order[keep[np.maximum.accumulate(np.where(starts, np.arange(len(f)), 0))]]
    # Lexicographic order ensures later rows cannot dominate earlier rows.
    keep = np.ones(len(f), bool)
    ordered = f[order]
    for i, row in enumerate(ordered):
        if keep[i]:
            tail = ordered[i + 1:]
            keep[i + 1:] &= ~((row <= tail).all(axis=1) & (row < tail).any(axis=1))
    return np.sort(order[keep])


def hypervolume(f, reference):
    """Exact union of boxes by dimension sweep. Outside points contribute zero."""
    f = f[(f < reference).all(axis=1)]
    if not len(f):
        return 0.0
    if f.shape[1] == 1:
        return float(reference[0] - f.min())
    if f.shape[1] == 2:
        ordered = f[np.argsort(f[:, 0])]
        widths = np.diff(np.r_[ordered[:, 0], reference[0]])
        return float(widths @ (reference[1] - np.minimum.accumulate(ordered[:, 1])))
    f = np.unique(f, axis=0)
    f = f[nondominated(f)]
    if len(f) == 1:
        return float(np.prod(reference - f[0]))
    f = f[np.argsort(f[:, -1])]
    if f.shape[1] > 3:
        # Add only the uncovered part of each box. Earlier boxes all cover
        # the current height, so their intersections need one fewer dimension.
        total = 0.0
        base = reference[:-1]
        for i, row in enumerate(f):
            footprint = np.prod(base - row[:-1])
            overlap = np.maximum(f[:i, :-1], row[:-1])
            exclusive = footprint - hypervolume(overlap, base)
            total += max(0., exclusive) * (reference[-1] - row[-1])
        return float(total)
    widths = np.diff(np.r_[f[:, -1], reference[-1]])
    return sum(width * hypervolume(f[:i+1, :-1], reference[:-1])
               for i, width in enumerate(widths) if width > 0)


def directions(m, n, rng):
    """Simplex lattice when possible, otherwise spread out a seeded design."""
    if n == 1:
        return np.full((1, m), 1 / m)
    p = _partitions(m, n)
    if p is not None:
        # Stars and bars give every integer composition of p exactly once.
        cuts = np.array(list(combinations(range(1, p + m), m - 1)))
        return (np.diff(cuts, axis=1, prepend=0, append=p+m) - 1) / p
    if n < m:
        return rng.dirichlet(np.ones(m), n)
    selected = np.empty((n, m))
    selected[:m] = np.eye(m)
    pool = rng.dirichlet(np.ones(m), 8 * n)
    distance = cdist(pool, selected[:m]).min(axis=1)
    for i in range(m, n):
        selected[i] = pool[distance.argmax()]
        distance = np.minimum(distance, np.linalg.norm(pool - selected[i], axis=1))
    return selected


def crowding(f):
    """Normalized neighbors along each objective, with infinite boundary scores."""
    score = np.zeros(len(f))
    if len(f) < 3:
        return np.full(len(f), np.inf)
    for col in f.T:
        order = np.argsort(col, kind="stable")
        span = col[order[-1]] - col[order[0]]
        if span > 0:
            score[order[[0, -1]]] = np.inf
            score[order[1:-1]] += (col[order[2:]] - col[order[:-2]]) / span
    return score


def variation(a, b, rng, binary, eta=15, crossover=0.9):
    """Draw one bounded SBX child per pair, then polynomial mutation (eta 20)."""
    n, d = a.shape
    active = rng.random((n, 1)) < crossover
    mutate = rng.random(a.shape) < 1 / d
    if binary:
        cuts = np.sort(rng.integers(0, d + 1, (n, 2)), axis=1)
        between = (np.arange(d) >= cuts[:, :1]) & (np.arange(d) < cuts[:, 1:])
        child = np.where(active & between, b, a)
        return np.where(mutate, 1 - child, child)

    lo, hi = np.minimum(a, b), np.maximum(a, b)
    delta = hi - lo
    u = rng.random(a.shape)

    def spread(room):
        beta = 1 + 2 * room / np.maximum(delta, EPS)
        # Above this bound beta^(-eta-1) rounds away in the subtraction.
        # Nearly identical parents can otherwise underflow even on inactive genes.
        limit = np.finfo(float).eps ** (-1 / (eta + 1))
        q = u * (2 - np.minimum(beta, limit) ** (-eta - 1))
        return np.where(q <= 1, q, 1 / (2 - q)) ** (1 / (eta + 1))

    side = np.where(rng.random(a.shape) < 0.5, -spread(lo), spread(1 - hi))
    cross = active & (delta > EPS) & (rng.random(a.shape) < 0.5)
    x = np.clip(np.where(cross, (lo + hi + side * delta) / 2, a), 0, 1)
    r = rng.random(a.shape)
    room = np.where(r < 0.5, x, 1 - x)
    q = 2 * np.minimum(r, 1 - r)
    step = 1 - (q + (1 - q) * (1 - room) ** 21) ** (1 / 21)
    return np.clip(x + mutate * np.sign(r - 0.5) * step, 0, 1)


def differential_trials(x, rng):
    """DE/rand/1/bin with dithered scale, mandatory crossover and boundary repair."""
    n, d = x.shape
    parents = [rng.choice(np.delete(np.arange(n), i), 3, replace=False) for i in range(n)]
    a, b, c = x[np.asarray(parents).T]
    donor = a + rng.random((n, 1)) * (b - c)
    mask = rng.random(x.shape) < 0.5
    mask[np.arange(n), rng.integers(d, size=n)] = True
    return np.where(mask, np.clip(donor, 0, 1), x)
