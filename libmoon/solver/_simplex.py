"""Shared projections for simplex-constrained dual variables."""

import torch
from torch import Tensor


def project_simplex(v: Tensor) -> Tensor:
    """Euclidean projection. Shifts leave the projection unchanged."""
    v = v - v.max()
    ordered = v.sort(descending=True).values
    ranks = torch.arange(1, v.numel() + 1, device=v.device, dtype=v.dtype)
    thresholds = (ordered.cumsum(0) - 1) / ranks
    return (v - thresholds.max()).clamp_min(0)
