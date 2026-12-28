"""Smooth Tchebycheff set scalarization from Lin et al. (ICLR 2025)."""

import math
from numbers import Real

import torch


def stch_set_loss(objectives, mu=0.1):
    """Smooth worst of the best per-objective losses over a set of decisions.

    Implements the equal-temperature, equal-weight version used in the
    STCH-Set quadratic experiment. Rows are solutions, columns are objectives.
    """
    if (not isinstance(objectives, torch.Tensor) or objectives.ndim != 2 or not objectives.numel()
            or not objectives.is_floating_point() or not torch.isfinite(objectives).all()):
        raise ValueError("Expected a finite floating tensor of shape (K, m)")
    if isinstance(mu, bool) or not isinstance(mu, Real) or not math.isfinite(mu) or mu <= 0:
        raise ValueError("mu must be positive and finite")
    best = -torch.logsumexp(-objectives / mu, dim=0)
    return mu * torch.logsumexp(best, dim=0)
