"""Stein variational hypernetwork update for preference-conditioned minimization.

SVH-PSL, AAAI 2025, Eqs. 9, 14 and 15.  https://ojs.aaai.org/index.php/AAAI/article/view/34167
"""

import math

import torch


def _kernel(values, active, local):
    """Row i uses the objective active for preference i in the local kernel."""
    # An off-diagonal median is well defined even for a two-particle batch.
    # Bandwidths are statistics, not differentiable model outputs.
    n = len(values)
    i, j = torch.triu_indices(n, n, 1, device=values.device)
    gaps = (values.detach()[i] - values.detach()[j]).abs()
    if not local:
        gaps = torch.linalg.vector_norm(gaps, dim=1, keepdim=True)
    stats = gaps if gaps.dtype == torch.double else gaps.float()
    widths = torch.quantile(stats, 0.5, dim=0).to(values.dtype)
    widths = torch.where(widths > 0, widths, gaps.amax(0))
    widths = widths.clamp_min(torch.finfo(values.dtype).eps)
    if local:
        columns = values[:, active].T
        differences = (columns.diagonal()[:, None] - columns) / widths[active, None]
        squared = differences.square()
    else:
        squared = ((values[:, None] - values[None, :]) / widths).square().sum(-1)
    return torch.exp(-0.5 * squared)


def svh_loss(values, preferences, ideal=None, *, alpha=0.1, local=True):
    """Return a scalar whose backward pass gives the mean SVH update.

    Weight each source Chebyshev gradient by its total incoming kernel mass.
    Detach only that multiplier. Minimizing the live kernel sum repels nearby
    particles, since gradient descent moves against their similarity gradient.
    """
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    if values.ndim != 2 or min(values.shape) < 2 or not values.is_floating_point():
        raise ValueError("SVH needs at least two particles and two objectives")
    r = torch.as_tensor(preferences, dtype=values.dtype, device=values.device)
    if r.shape != values.shape or not torch.isfinite(r).all() or (r < 0).any():
        raise ValueError("Expected one finite nonnegative preference per objective vector")
    mass = r.sum(1, keepdim=True)
    if (mass <= 0).any() or not torch.isfinite(mass).all():
        raise ValueError("Preferences need finite positive mass")
    z = values.new_zeros(values.size(1)) if ideal is None else torch.as_tensor(
        ideal, dtype=values.dtype, device=values.device
    )
    if z.shape not in ((values.size(1),), (1, values.size(1))) or not torch.isfinite(z).all():
        raise ValueError("Invalid ideal point")
    if not torch.isfinite(values).all():
        raise FloatingPointError("Nonfinite SVH objective values")
    energy, active = ((r / mass) * (values - z.detach()).abs()).max(1)
    kernel = _kernel(values, active, local)
    return (kernel.detach() * energy[None, :] + alpha * kernel).mean()
