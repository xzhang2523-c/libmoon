"""Normalized area of the union of client-accuracy radar polygons."""

import math

import numpy as np
import torch


def _edge(a, b):
    """Outer boundary in the basis of two consecutive unit spokes.

    Each polygon contributes a triangle under the line y = b * (1 - x/a).
    Process lines by decreasing slope magnitude. A line that starts below
    an earlier one and ends sooner cannot contribute to the upper envelope.
    """
    pairs = []
    high = 0.
    for x, y in sorted(zip(a, b), reverse=True):
        if x > 0 and y > high:
            pairs.append((x, y))
            high = y

    # For each active line keep the abscissa where it takes over. The
    # intercepts move strictly right and down, so there are no parallel ties.
    hull = []
    for x, y in reversed(pairs):
        start = 0.
        while hull:
            left, top, previous = hull[-1]
            start = left * ((top - y) / (top - y * (left / x)))
            if start > previous:
                break
            hull.pop()
        hull.append((x, y, start))

    # Preserve zero-area spikes at the axes for the displayed outline.
    yield max(a), 0.
    yield (hull[-1][0] if hull else 0.), 0.
    for x, y, start in reversed(hull):
        yield start, y * (1 - start / x)
    yield 0., max(b)


def _radar_geometry(scores):
    if isinstance(scores, torch.Tensor):
        scores = scores.detach().cpu().numpy()
    values = np.asarray(scores)
    if (values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 3
            or values.dtype.kind not in "biuf" or not np.isfinite(values).all()
            or np.min(values) < 0 or np.max(values) > 1):
        raise ValueError("Expected a finite [models, clients] accuracy matrix in [0, 1] "
                         "with at least one model and three clients")
    values = values.astype(float, copy=False)
    count = values.shape[1]
    angles = np.arange(count) * (2 * np.pi / count)
    spokes = np.column_stack((np.cos(angles), np.sin(angles)))
    areas, outline = [], []
    for i in range(count):
        j = (i + 1) % count
        points = np.array(list(_edge(values[:, i], values[:, j])))
        x, y = points.T
        # The common sin(2*pi/count)/2 factor cancels against the unit polygon.
        areas.append(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))
        outline.append(points @ spokes[[i, j]])
    return float(np.clip(math.fsum(areas) / count, 0, 1)), np.concatenate(outline)


def compute_radar_coverage(client_accuracies):
    """Fraction of the all-ones radar polygon covered by at least one model.

    Rows are models. Columns are equally spaced clients in a fixed cyclic
    order, with higher-is-better accuracies in [0, 1]. Use the same order
    and held-out data for every comparison. Return a float in [0, 1].
    An accuracy of 0.5 on every spoke covers 0.25 of the reference area.
    """
    return _radar_geometry(client_accuracies)[0]
