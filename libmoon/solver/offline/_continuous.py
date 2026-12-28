"""Shared data conventions for continuous offline generators."""

import math

import torch
from torch import nn


def positive_int(**sizes):
    for key, value in sizes.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")


def mlp(inputs, hidden, outputs, like):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
                         nn.SiLU(), nn.Linear(hidden, outputs)).to(like)


def directions(count, m, like):
    """Evenly spaced rays in 2D, thinned Das-Dennis lattice otherwise."""
    positive_int(count=count)
    if count == 1:
        return like.new_full((1, m), 1 / m)
    if m == 2:
        t = torch.linspace(0, 1, count, device=like.device, dtype=like.dtype)
        return torch.stack([t, 1 - t], 1)
    from pymoo.util.ref_dirs import get_reference_directions
    n = 1
    while math.comb(n + m - 1, m - 1) < count:
        n += 1
    rays = like.new_tensor(get_reference_directions("das-dennis", m, n_partitions=n))
    if len(rays) == count:
        return rays
    chosen = [0]
    d = (rays - rays[0]).square().sum(1)
    while len(chosen) < count:
        chosen.append(int(d.argmax()))
        d = d.minimum((rays - rays[chosen[-1]]).square().sum(1))
    return rays[chosen]


class ContinuousData:
    def __init__(self, x, y):
        x = torch.as_tensor(x).detach().clone()
        y = torch.as_tensor(y, device=x.device, dtype=x.dtype).detach().clone()
        if (x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 2 or not x.shape[1]
                or y.shape[1] < 2 or x.dtype not in (torch.float32, torch.float64)
                or not torch.isfinite(x).all() or not torch.isfinite(y).all()):
            raise ValueError("Expected finite paired continuous data X[N,D], Y[N,M], N,M >= 2")
        self.lower, self.upper = x.amin(0), x.amax(0)
        self.mean = x.mean(0)
        self.std = x.std(0, unbiased=False).clamp_min(torch.finfo(x.dtype).eps)
        self.x = (x - self.mean) / self.std
        self.ideal = y.amin(0)
        self.scale = (y.amax(0) - self.ideal).clamp_min(torch.finfo(x.dtype).eps)
        self.y = (y - self.ideal) / self.scale

    def restore(self, x):
        if not torch.isfinite(x).all():
            raise FloatingPointError("Non-finite generated design")
        return (x * self.std + self.mean).clamp(self.lower, self.upper)
