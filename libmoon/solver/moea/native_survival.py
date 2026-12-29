"""Environmental selection for the LibMOON backend. See docs/MOEA_CATALOG.md."""
import numpy as np
from scipy.spatial.distance import cdist

from .native_ops import EPS, crowding, dominates, hypervolume, ranks


def split_front(rank, n):
    level = np.partition(rank, n - 1)[n - 1]
    return np.flatnonzero(rank < level), np.flatnonzero(rank == level)


def nsga2(f, n):
    rank = ranks(f)
    keep, last = split_front(rank, n)
    order = np.argsort(-crowding(f[last]), kind="stable")
    return np.r_[keep, last[order[:n-len(keep)]]]


def sms(f, n):
    """One-child environmental selection by exclusive dominated volume."""
    if len(f) == n:
        return np.arange(n)
    rank = ranks(f)
    last = np.flatnonzero(rank == rank.max())
    if len(last) == 1:
        loser = last[0]
    else:
        # Use a local, scaled reference, independent of the reporting point.
        scaled = (f - f.min(axis=0)) / np.maximum(np.ptp(f, axis=0), EPS)
        points = scaled[last]
        ref = np.full(f.shape[1], 1.1)
        remaining = [hypervolume(np.delete(points, i, axis=0), ref) for i in range(len(points))]
        loser = last[np.argmax(remaining)]
    return np.delete(np.arange(len(f)), loser)


def strength(f):
    dom = dominates(f)
    raw = dom.T @ dom.sum(axis=1)
    scaled = (f - f.min(axis=0)) / np.maximum(np.ptp(f, axis=0), EPS)
    distances = cdist(scaled, scaled)
    np.fill_diagonal(distances, np.inf)
    k = max(int(np.sqrt(len(f))) - 1, 0)
    density = 1 / (2 + np.partition(distances, k, axis=1)[:, k])
    return raw + density, distances


def spea2(f, n):
    fitness, distances = strength(f)
    keep = np.flatnonzero(fitness < 1)
    if len(keep) <= n:
        return np.argsort(fitness, kind="stable")[:n]
    while len(keep) > n:
        # Break ties on the nearest neighbor by the second nearest, and so on.
        ordered = np.sort(distances[np.ix_(keep, keep)], axis=1)
        drop = np.lexsort(ordered.T[::-1])[0]
        keep = np.delete(keep, drop)
    return keep


def normalize(f, first, ideal=None, *, axis_corners=False):
    """Fit the intercept hyperplane through ASF extremes, with a degenerate fallback."""
    m = f.shape[1]
    shifted = f - (f.min(axis=0) if ideal is None else ideal)
    if axis_corners:
        # AGE chooses the closest point to each coordinate axis.
        squared = shifted[first] ** 2
        extremes = first[(squared.sum(axis=1, keepdims=True) - squared).argmin(axis=0)]
    else:
        weights = np.maximum(np.eye(m), 1e-6)
        extremes = first[[np.max(shifted[first] / w, axis=1).argmin() for w in weights]]
    scale = shifted[first].max(axis=0)
    if len(np.unique(extremes)) == m:
        try:
            plane = np.linalg.solve(shifted[extremes], np.ones(m))
            if np.all(plane > EPS) and np.all(np.isfinite(plane)):
                scale = 1 / plane
        except np.linalg.LinAlgError:
            pass
    scale = np.where(scale > EPS, scale, np.maximum(shifted.max(axis=0), EPS))
    return shifted / scale, scale, np.unique(extremes)


def associate(f, vectors):
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), EPS)
    squared = np.maximum((f * f).sum(axis=1, keepdims=True) - (f @ unit.T) ** 2, 0)
    niche = squared.argmin(axis=1)
    return niche, np.sqrt(squared[np.arange(len(f)), niche])


def aspiration_grid(grid, targets, ideal, scale, mu=0.05):
    centered = mu * (grid - grid.mean(axis=0))
    targets = np.maximum((targets - ideal) / scale, 0)
    targets[targets.sum(axis=1) < EPS] = 1
    centers = targets / targets.sum(axis=1, keepdims=True)
    local = np.maximum(centers[:, None, :] + centered, 0).reshape(-1, len(scale))
    return np.vstack((local / local.sum(axis=1, keepdims=True), np.eye(len(scale))))


def nsga3(f, n, vectors, rng, ideal, targets=None):
    rank = ranks(f)
    normalized, scale, _ = normalize(f, np.flatnonzero(rank == 0), ideal)
    if targets is not None:
        vectors = aspiration_grid(vectors, targets, ideal, scale)
    niche, distance = associate(normalized, vectors)
    keep, last = split_front(rank, n)
    occupancy = np.bincount(niche[keep], minlength=len(vectors))
    chosen = list(keep)
    while len(chosen) < n:
        available = np.unique(niche[last])
        least = occupancy[available].min()
        j = rng.choice(available[occupancy[available] == least])
        candidates = last[niche[last] == j]
        i = candidates[distance[candidates].argmin()] if occupancy[j] == 0 else rng.choice(candidates)
        chosen.append(i)
        last = last[last != i]
        occupancy[j] += 1
    return np.array(chosen, dtype=int)


def preference_rank(f, targets, rank):
    first = f[rank == 0]
    scale = np.ptp(first, axis=0)
    scale = np.where(scale > EPS, scale, np.maximum(np.ptp(f, axis=0), EPS))
    distance = cdist(f / scale, targets / scale) / np.sqrt(f.shape[1])
    scores = np.empty(len(f))
    for level in np.unique(rank):
        ids = np.flatnonzero(rank == level)
        positions = np.argsort(np.argsort(distance[ids], axis=0), axis=0)
        scores[ids] = positions.min(axis=1)
    return scores, f / scale


def rnsga2(f, n, targets, epsilon=0.001):
    rank = ranks(f)
    scores, scaled = preference_rank(f, targets, rank)
    keep, last = split_front(rank, n)
    candidates = last[np.argsort(scores[last], kind="stable")]
    separated, crowded = [], []
    while len(candidates):
        i = candidates[0]
        separated.append(i)
        candidates = candidates[1:]
        close = np.linalg.norm(scaled[candidates] - scaled[i], axis=1) < epsilon * np.sqrt(f.shape[1])
        crowded.extend(candidates[close])
        candidates = candidates[~close]
    return np.r_[keep, np.array((separated + crowded)[:n-len(keep)], dtype=int)]


def rvea(f, vectors, ideal, progress):
    translated = f - ideal
    length = np.linalg.norm(translated, axis=1)
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), EPS)
    cos = unit @ unit.T
    np.fill_diagonal(cos, -1)
    gamma = np.arccos(np.clip(cos.max(axis=1), -1, 1))
    angles = np.arccos(np.clip((translated @ unit.T) / np.maximum(length[:, None], EPS), -1, 1))
    niche = angles.argmin(axis=1)
    factor = f.shape[1] if f.shape[1] > 2 else 1
    penalty = factor * progress ** 2 * angles.min(axis=1) / np.maximum(gamma[niche], EPS)
    apd = length * (1 + penalty)
    ids = np.argsort(apd)
    return ids[np.unique(niche[ids], return_index=True)[1]]


def geometry(point, second):
    """Fit sum(x_j ** p) = 1. AGE-II refines the curvature using Newton steps."""
    point = np.clip(point, EPS, 1)
    if point.mean() >= 1 - EPS:
        return 1.0
    p = np.log(1 / len(point)) / np.log(point.mean())
    if second:
        for _ in range(30):
            terms = point ** p
            slope = terms @ np.log(point)
            if abs(slope) < EPS:
                break
            update = (terms.sum() - 1) / slope
            p = max(0.1, p - update)
            if abs(update) < 1e-6:
                break
    return float(np.clip(p, 0.1, 20))


def age_scores(f, rank, second):
    first = np.flatnonzero(rank == 0)
    z, _, extremes = normalize(f, first, axis_corners=True)
    other = np.setdiff1d(first, extremes)
    p = 1.0
    if len(other):
        # AGE uses the diagonal. AGE-II fits the interior point nearest the ideal.
        candidates = z[other] if second else z[other] - z[other].mean(axis=1, keepdims=True)
        p = geometry(z[other[np.linalg.norm(candidates, axis=1).argmin()]], second)
    proximity = np.maximum(np.sum(z ** p, axis=1) ** (1 / p), EPS)
    score = 1 / proximity
    score[extremes] = np.inf
    if not len(other):
        return score

    if second:
        surface = z / proximity[:, None]

    def distances(i):
        if not second:
            return np.sum(np.abs(z - z[i]) ** p, axis=1) ** (1 / p)
        middle = (surface + surface[i]) / 2
        scale = np.maximum((middle ** p).sum(axis=1, keepdims=True) ** (1 / p), EPS)
        projected = middle / scale
        return (np.linalg.norm(surface - projected, axis=1)
                + np.linalg.norm(surface[i] - projected, axis=1))

    # Incrementally maintain distances to the two closest selected designs.
    nearest = np.full((len(f), 2), np.inf)
    pending = list(extremes)
    while len(other):
        for i in pending:
            nearest = np.sort(np.column_stack((nearest, distances(i))), axis=1)[:, :2]
        spread = np.where(np.isfinite(nearest), nearest, 0).sum(axis=1)
        value = spread[other] / proximity[other]
        best = value.argmax()
        i = other[best]
        score[i] = value[best]
        pending = [i]
        other = np.delete(other, best)
    return score


def age(f, n, second):
    rank = ranks(f)
    score = age_scores(f, rank, second)
    return np.lexsort((-score, rank))[:n]
