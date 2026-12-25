"""Exact comparison of a represented objective vector to a ray-distance gate."""
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import torch


def ray_band_state(values, preference, tolerance, approximation):
    """Return distance and strict band membership, resolving rounding near the gate.

    The threshold is not widened. Near it, compare squared distances using
    exact rational representations of the input floating-point values. This
    prevents two algebraically equivalent floating-point projections from
    selecting opposite PMGDA branches at the boundary.
    """
    v = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else np.asarray(values)
    p = preference.detach().cpu().numpy() if isinstance(preference, torch.Tensor) else np.asarray(preference)
    if (v.ndim != 1 or p.shape != v.shape or len(v) < 2 or not np.isfinite(v).all()
            or not np.isfinite(p).all() or not np.any(p != 0)):
        raise ValueError('Ray gate requires finite matching nonzero vectors')
    if not np.isfinite(tolerance) or tolerance < 0 or not np.isfinite(approximation):
        raise ValueError('Ray gate requires a finite nonnegative tolerance and distance')
    floating = [a.dtype for a in (v, p) if a.dtype.kind == 'f']
    eps = max((np.finfo(dtype).eps for dtype in floating), default=np.finfo(float).eps)
    # This selects arithmetic precision; it does not alter the accepted band.
    scale = max(1., float(np.max(np.abs(v))), float(tolerance))
    if abs(float(approximation) - float(tolerance)) > 64 * eps * scale:
        return float(approximation), bool(approximation <= tolerance), False
    f = [Fraction.from_float(float(x)) for x in v]
    r = [Fraction.from_float(float(x)) for x in p]
    numerator = sum((f[i] * r[j] - f[j] * r[i]) ** 2
                    for i in range(len(f)) for j in range(i + 1, len(f)))
    denominator = sum(x * x for x in r)
    threshold = Fraction.from_float(float(tolerance))
    inside = numerator <= threshold * threshold * denominator
    squared = numerator / denominator
    with localcontext() as context:
        context.prec = 80
        distance = (Decimal(squared.numerator) / Decimal(squared.denominator)).sqrt()
    return float(distance), bool(inside), True
