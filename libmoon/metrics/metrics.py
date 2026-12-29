"""Metrics for minimization. Inputs are finite matrices of shape (points, objectives).

Distance metrics need at least two points. A singleton has zero spacing/sparsity;
empty HV is zero. Undefined angles and empty summaries raise ValueError.
"""
import numpy as np
import torch

from .radar import compute_radar_coverage


def _matrix(values, min_rows=1):
    values = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else np.asarray(values)
    if values.ndim != 2 or values.shape[0] < min_rows or values.shape[1] < 1:
        raise ValueError(f"Expected a matrix with at least {min_rows} rows and one column")
    if not np.isfinite(values).all():
        raise ValueError("Metric inputs must be finite")
    return values


def _paired(sols, prefs):
    sols, prefs = _matrix(sols), _matrix(prefs)
    if sols.shape != prefs.shape:
        raise ValueError("Each solution must have one preference vector of the same dimension")
    if np.any(np.linalg.norm(prefs, axis=1) == 0):
        raise ValueError("Preference vectors must be nonzero")
    return sols, prefs


def adj_matrix(solutions):
    _matrix(solutions, min_rows=2)
    n = len(solutions)
    if isinstance(solutions, torch.Tensor):
        mat = torch.cdist(solutions, solutions)
        return mat[~torch.eye(n, dtype=torch.bool, device=solutions.device)]
    from scipy.spatial.distance import cdist
    return cdist(solutions, solutions)[~np.eye(n, dtype=bool)]


def compute_lmin(solutions):
    distances = adj_matrix(solutions)
    return distances.min()


def compute_soft_lmin(solutions):
    distances = adj_matrix(solutions)
    if isinstance(distances, torch.Tensor):
        return -torch.logsumexp(-20 * distances, dim=0) / 20
    return -np.logaddexp.reduce(-20 * distances) / 20


def compute_sparsity(objs):
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

    objs = _matrix(objs)
    objs = objs[NonDominatedSorting().do(objs, only_non_dominated_front=True)]
    return np.square(np.diff(np.sort(objs, axis=0), axis=0)).sum() / (len(objs) - 1) if len(objs) > 1 else 0.0


def compute_spacing(sols):
    """Population std of nearest Euclidean distances (historical LibMOON definition)."""
    sols = _matrix(sols)
    if len(sols) == 1:
        return 0.0
    from scipy.spatial.distance import cdist
    distances = cdist(sols, sols)
    np.fill_diagonal(distances, np.inf)
    return distances.min(axis=1).std()


def compute_hv(sols, problem_name=None, ref_point=None):
    """Dominated hypervolume for minimization; points outside ref contribute nothing.

    Supply ref_point for reproducible experiments. Named defaults use the same
    reference as gradient solvers. The reference must stay fixed across runs.
    """
    from pymoo.indicators.hv import HV
    from libmoon.util.constant import get_hv_ref
    sols = _matrix(sols, min_rows=0)
    if ref_point is None:
        if problem_name is None:
            raise ValueError("Supply ref_point or problem_name")
        ref_point = get_hv_ref(problem_name, n_obj=sols.shape[1])
    ref = np.asarray(ref_point, dtype=float)
    if ref.shape != (sols.shape[1],) or not np.isfinite(ref).all():
        raise ValueError("ref_point must be finite and match the objective dimension")
    return float(HV(ref_point=ref)(sols)) if len(sols) else 0.0


def compute_pbi(sols, prefs, coeff=5.0):
    sols, prefs = _paired(sols, prefs)
    directions = prefs / np.linalg.norm(prefs, axis=1, keepdims=True)
    d1 = (sols * directions).sum(axis=1)
    d2 = np.linalg.norm(sols - directions * d1[:, None], axis=1)
    return np.mean(d1 + coeff * d2)


def compute_inner_product(sols, prefs):
    sols, prefs = _paired(sols, prefs)
    return (sols * prefs).sum(axis=1).mean()


def compute_span(sols):
    return np.ptp(_matrix(sols), axis=0).min()


def compute_cross_angle(sols, prefs):
    sols, prefs = _paired(sols, prefs)
    norms = np.linalg.norm(sols, axis=1) * np.linalg.norm(prefs, axis=1)
    if np.any(norms == 0):
        raise ValueError("Angle is undefined for a zero solution vector")
    cosine = (sols * prefs).sum(axis=1) / norms
    return np.rad2deg(np.arccos(np.clip(cosine, -1, 1))).mean()


def compute_indicators(objs, prefs, problem_name='ZDT1', ref_point=None, *, client_accuracies=None):
    """Summary for >=2 points. Optionally provide same-row client accuracies.

    Spacing/sparsity retain the legacy factor 100. Radar coverage is a
    fraction on a separate, higher-is-better client matrix.
    """
    result = {
        'lmin': compute_lmin(objs),
        'soft_lmin': compute_soft_lmin(objs),
        'spacing': compute_spacing(objs) * 100,
        'sparsity': compute_sparsity(objs) * 100,
        'hv': compute_hv(objs, problem_name, ref_point=ref_point),
        'inner_product': compute_inner_product(objs, prefs),
        'cross_angle': compute_cross_angle(objs, prefs),
        'pbi': compute_pbi(objs, prefs),
        'span': compute_span(objs),
    }
    if client_accuracies is not None:
        if len(client_accuracies) != len(objs):
            raise ValueError("Expected one client accuracy row per solution")
        result['radar_coverage'] = compute_radar_coverage(client_accuracies)
    return result
