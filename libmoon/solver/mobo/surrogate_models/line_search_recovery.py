"""Line-search recovery qualified for the Adult PSL-DirHV-EI workflow."""

import numpy as np
from scipy.optimize import minimize
from sklearn.utils.optimize import _check_optimize_result

from .gaussian_process import GaussianProcess

ADULT_ORACLE = 'adult.income_error_demographic_parity.logistic_hpo.v1'
POLICY = 'projected_newton_integrated.v1'
GTOL = 1e-5


def _projected_norm(theta, gradient, bounds):
    projected = theta - np.clip(theta - gradient, bounds[:, 0], bounds[:, 1])
    return float(np.max(np.abs(projected)))


def _polish(objective, initial, bounds):
    """Try one feasible Newton step using integrated directional derivatives."""
    lower, upper = bounds.T
    _, gradient = objective(initial)
    initial_norm = _projected_norm(initial, gradient, bounds)
    if not np.isfinite(initial_norm) or initial_norm <= GTOL:
        return None

    columns = []
    for axis in range(len(initial)):
        left, right = initial.copy(), initial.copy()
        left[axis] = max(lower[axis], left[axis] - 1e-3)
        right[axis] = min(upper[axis], right[axis] + 1e-3)
        if right[axis] == left[axis]:
            columns.append(np.zeros_like(gradient))
            continue
        _, g_left = objective(left)
        _, g_right = objective(right)
        columns.append((g_right - g_left) / (right[axis] - left[axis]))
    curvature = np.column_stack(columns)
    curvature = (curvature + curvature.T) / 2
    if not np.isfinite(curvature).all():
        return None
    try:
        smallest = np.linalg.eigvalsh(curvature)[0]
    except np.linalg.LinAlgError:
        return None
    curvature += max(0., 1e-6 - smallest) * np.eye(len(initial))

    def quadratic(delta):
        product = curvature @ delta
        return float(gradient @ delta + (delta @ product) / 2), gradient + product

    local_bounds = np.clip(bounds - initial[:, None], -.01, .01)
    local = minimize(quadratic, np.zeros_like(initial), method='L-BFGS-B', jac=True,
                     bounds=local_bounds, options={'gtol': 1e-12, 'ftol': 0.})
    if not local.success or not np.isfinite(local.x).all():
        return None

    for exponent in range(8):
        theta = np.clip(initial + local.x * 2.**(-exponent), lower, upper)
        delta = theta - initial
        slope_initial = float(gradient @ delta)
        if slope_initial >= 0.:
            continue
        value, gradient_after = objective(theta)
        final_norm = _projected_norm(theta, gradient_after, bounds)
        if not np.isfinite(value) or not final_norm <= GTOL:
            continue

        # Two Simpson estimates of the same likelihood change avoid
        # cancellation from subtracting the absolute likelihood values.
        def slope(fraction):
            return float(objective(initial + fraction * delta)[1] @ delta)

        slope_half = slope(.5)
        slope_end = float(gradient_after @ delta)
        coarse = (slope_initial + 4 * slope_half + slope_end) / 6
        fine = (slope_initial + 4 * slope(.25) + 2 * slope_half + 4 * slope(.75) + slope_end) / 12
        if max(coarse, fine) + abs(coarse - fine) < 1e-4 * slope_initial:
            return dict(theta=theta.tolist(), nll=float(value), initial_projected=initial_norm,
                        final_projected=final_norm, integrated_decrease=-fine,
                        quadrature_difference=abs(coarse - fine), halvings=exponent)
    return None


def adult_psldirhvei_gp(n_var, n_obj):
    """Return the original GP with recovery enabled and per-fit receipts."""
    model = GaussianProcess(n_var, n_obj)
    records = []

    def optimize(objective, initial, bounds):
        native = minimize(objective, initial, method='L-BFGS-B', jac=True, bounds=bounds)
        message = str(native.message)
        record = dict(objective=len(records), status=int(native.status), success=bool(native.success),
                      line_search_failed=(native.status == 2 and
                                          ('LNSRCH' in message or message.strip() == 'ABNORMAL:')),
                      message=message)
        records.append(record)
        if record['line_search_failed']:
            candidate = _polish(objective, native.x, np.asarray(bounds))
            record.update(native_theta=native.x.tolist(), recovery=candidate)
            if candidate is not None:
                return np.asarray(candidate['theta']), candidate['nll']
        _check_optimize_result('lbfgs', native)
        score = native.fun if native.success else objective(native.x, eval_gradient=False)
        return native.x, score

    for gp in model.gps:
        gp.optimizer = optimize
    return model, records
