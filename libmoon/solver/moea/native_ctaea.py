"""Two-archive updates and restricted mating for C-TAEA (Li et al., 2019)."""
import numpy as np
from scipy.spatial.distance import cdist

from .native_ops import EPS, dominates, nondominated, ranks
from .native_survival import associate, split_front


def _regions(f, ideal, vectors):
    shifted = f - ideal
    scaled = shifted / np.maximum(shifted.max(axis=0), EPS)
    region, _ = associate(scaled, vectors)
    scalar = np.max(shifted / np.maximum(vectors[region], 1e-6), axis=1)
    return region, scalar


def convergence(f, cv, ideal, vectors, rng):
    n = len(vectors)
    good = np.flatnonzero(cv == 0)
    if len(good) == n:
        return good
    if len(good) < n:
        bad = np.flatnonzero(cv > 0)
        _, scalar = _regions(f[bad], ideal, vectors)
        # Treat constraint violation and regional fitness as two objectives.
        rank = ranks(np.column_stack((cv[bad], scalar)))
        order = np.lexsort((cv[bad], rank))
        return np.r_[good, bad[order[:n-len(good)]]]

    better, last = split_front(ranks(f[good]), n)
    pool = good[np.r_[better, last]]
    region, scalar = _regions(f[pool], ideal, vectors)
    distance = cdist(f[pool], f[pool])
    np.fill_diagonal(distance, np.inf)
    keep = np.arange(len(pool))
    while len(keep) > n:
        count = np.bincount(region[keep], minlength=n)
        crowded = rng.choice(np.flatnonzero(count == count.max()))
        local = keep[region[keep] == crowded]
        near = distance[np.ix_(local, local)].min(axis=1)
        tied = local[near == near.min()]
        drop = tied[scalar[tied].argmax()]
        keep = keep[keep != drop]
    return pool[keep]


def diversity(ca, candidates, ideal, vectors):
    """Fill underrepresented regions without filtering infeasible designs."""
    n = len(vectors)
    region, scalar = _regions(np.vstack((ca, candidates)), ideal, vectors)
    occupancy = np.bincount(region[:n], minlength=n)
    bins = [np.flatnonzero(region[n:] == j) for j in range(n)]
    selected = []
    level = 1
    while len(selected) < n:
        for j, ids in enumerate(bins):
            for _ in range(min(len(ids), max(0, level - occupancy[j]))):
                front = ids[nondominated(candidates[ids])]
                i = front[scalar[n + front].argmin()]
                selected.append(i)
                ids = ids[ids != i]
                if len(selected) == n:
                    return np.array(selected)
            bins[j] = ids
        level += 1


def restricted_mating(x, f, cv, rng):
    """The first half is the convergence archive, the second half the diversity archive."""
    n = len(x) // 2
    dom = dominates(f)
    front = ~dom.any(axis=0)
    pc, pd = front[:n].sum() / len(f), front[n:].sum() / len(f)

    def tournament(offset):
        a, b = rng.integers(n, size=(2, n)) + offset
        fa, fb = cv[a] == 0, cv[b] == 0
        prefer_a = fa & (~fb | dom[a, b])
        prefer_b = fb & (~fa | dom[b, a])
        return x[np.where(prefer_a | (~prefer_b & (rng.random(n) < 0.5)), a, b)]

    return tournament(0 if pc > pd else n), tournament(np.where(rng.random(n) < pc, 0, n))
