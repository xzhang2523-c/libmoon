"""PHN-HVVS, Chen et al. (ICML 2025), Algorithms 1 and 2."""

import math

import torch
from torch.nn import functional as F


def voronoi_preferences(count, n_obj, *, seed=0, probes=1024, generations=12, population=8):
    """Sample one ray per simplex cell. Equal intervals suffice in two dimensions."""
    if any(type(n) is not int or n < 1 for n in (count, n_obj, probes, generations, population)):
        raise ValueError("Expected positive integer sampling sizes")
    if n_obj < 2 or probes < count:
        raise ValueError("Need at least two objectives and one probe per ray")
    rng = torch.Generator().manual_seed(seed)
    if n_obj == 2:
        t = (torch.arange(count) + torch.rand(count, generator=rng)) / count
        return torch.stack((t, 1 - t), 1)

    def uniform(*shape):
        return F.normalize(torch.empty(*shape, n_obj).exponential_(generator=rng), p=1, dim=-1)

    def partition(sites, points):
        labels = torch.cdist(points, sites).argmin(-1)
        sizes = sites.new_zeros(len(sites), count)
        sizes.scatter_add_(1, labels, torch.ones_like(labels, dtype=sites.dtype))
        return sizes.var(1, unbiased=False), labels

    sites = uniform(population, count)
    for _ in range(generations):
        points = uniform(probes)
        variance, _ = partition(sites, points)
        pairs = torch.randint(population, (2, population, 2), generator=rng)
        winners = pairs.gather(2, variance[pairs].argmin(2, keepdim=True)).squeeze(2)
        a, b = sites[winners]
        children = a.lerp(b, torch.rand(population, 1, 1, generator=rng))
        children += 0.05 * torch.randn(children.shape, generator=rng)
        all_sites = torch.cat((sites, F.normalize(children.clamp_min(1e-8), p=1, dim=2)))
        variance, labels = partition(all_sites, points)
        best = variance.argsort()[:population]
        sites = all_sites[best]
    # The probes are exchangeable. Use one member per cell, or its site
    # if no probe reached that cell in this finite Monte Carlo sample.
    grid = labels[best[0]]
    out = sites[0].clone()
    for i in range(count):
        candidates = points[grid == i]
        if len(candidates):
            out[i] = candidates[torch.randint(len(candidates), (), generator=rng)]
    return out


def _volume(points, ref):
    if not len(points):
        return points.sum()
    if points.shape[1] == 1:
        return ref[0] - points.min()
    order = points[:, 0].argsort()
    y = points[order]
    widths = torch.diff(torch.cat((y[:, 0], ref[:1])))
    if points.shape[1] == 2:
        return widths @ (ref[1] - torch.cummin(y[:, 1], 0).values)
    sections = [_volume(y[:i+1, 1:], ref[1:]) for i in range(len(y))]
    return widths @ torch.stack(sections)


def phn_hvvs_loss(losses, preferences, reference, *, penalty=0.1):
    """Exact negative HV plus the distance penalty of Eqs. 13–14.

    Each row can be a separate decision or the output of a shared hypernet.
    Recursive slicing is intended for small sets with few objectives.
    """
    if (losses.ndim != 2 or not len(losses) or losses.shape[1] < 2
            or not losses.is_floating_point() or not torch.isfinite(losses).all()):
        raise ValueError("Expected finite floating objectives (N,M), M >= 2")
    prefs = torch.as_tensor(preferences, dtype=losses.dtype, device=losses.device)
    ref = torch.as_tensor(reference, dtype=losses.dtype, device=losses.device)
    if (prefs.shape != losses.shape or not torch.isfinite(prefs).all() or (prefs < 0).any()
            or not torch.allclose(prefs.sum(1), torch.ones_like(losses[:, 0]))):
        raise ValueError("Expected a simplex preference for every objective row")
    if ref.shape != losses.shape[1:] or not torch.isfinite(ref).all() or not 0 <= penalty < math.inf:
        raise ValueError("Invalid reference or penalty")
    delta = losses - prefs
    residual = delta - delta.mean(1, keepdim=True)
    hv = _volume(losses[(losses < ref).all(1)], ref)
    return penalty * residual.norm(dim=1).sum() - hv
