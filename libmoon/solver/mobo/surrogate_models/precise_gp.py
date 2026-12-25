"""Opt-in, gradient-checked recovery for the library's Matérn 5/2 GP.

The fast SciPy fit remains the first attempt. A fit whose projected gradient
does not meet the original L-BFGS-B tolerance is continued on the *same*
likelihood, kernel bounds and diagonal noise using higher precision.  A failed
recovery raises instead of silently presenting an uncertified GP as fitted.
"""

from decimal import Decimal, localcontext

import numpy as np
from scipy.optimize import minimize

from .gaussian_process import GaussianProcess
from .line_search_recovery import GTOL, _polish, _projected_norm

POLICY = 'matern52_projected_gradient.v1'


class _ExtendedLikelihood:
    """Negative Matérn 5/2 log likelihood, centered before float conversion."""

    def __init__(self, x, y, alpha):
        self.x = np.asarray(x, dtype=np.longdouble)
        self.y = np.asarray(y, dtype=np.longdouble)
        self.noise = np.broadcast_to(np.asarray(alpha, dtype=np.longdouble), (len(x),))
        self.squared = (self.x[:, None, :] - self.x[None, :, :]) ** 2
        self.offset = None

    def __call__(self, theta):
        theta = np.asarray(theta, dtype=np.longdouble)
        amplitude, bias = np.exp(theta[0]), np.exp(theta[-1])
        scaled = self.squared * np.exp(-2 * theta[1:-1])[None, None, :]
        radius2 = 5 * np.sum(scaled, axis=-1)
        radius = np.sqrt(radius2)
        decay = np.exp(-radius)
        matern = (1 + radius + radius2 / 3) * decay
        covariance = amplitude * matern + bias
        np.fill_diagonal(covariance, amplitude + bias + self.noise)
        n = len(self.y)
        lower = np.zeros((n, n), dtype=np.longdouble)
        with np.errstate(invalid='raise', divide='raise', over='raise'):
            for j in range(n):
                lower[j, j] = np.sqrt(covariance[j, j] - lower[j, :j] @ lower[j, :j])
                lower[j+1:, j] = (covariance[j+1:, j] - lower[j+1:, :j] @ lower[j, :j]) / lower[j, j]
            inverse_lower = np.zeros_like(lower)
            for j in range(n):
                inverse_lower[j, j] = 1 / lower[j, j]
                inverse_lower[j, :j] = -(lower[j, :j] @ inverse_lower[:j, :j]) / lower[j, j]
            whitened = inverse_lower @ self.y
            coefficients = inverse_lower.T @ whitened
            inverse = inverse_lower.T @ inverse_lower
            weights = inverse - np.outer(coefficients, coefficients)
            loss = (whitened @ whitened) / 2 + np.log(np.diag(lower)).sum()
            if self.offset is None:
                self.offset = loss
            gradient = [np.sum(weights * amplitude * matern) / 2]
            common = weights * amplitude * (np.longdouble(5) / 3) * (1 + radius) * decay
            gradient.extend(np.sum(common * scaled[:, :, j]) / 2 for j in range(self.x.shape[1]))
            gradient.append(np.sum(weights * bias) / 2)
            value = float(loss - self.offset)
            gradient = np.asarray(gradient, dtype=np.float64)
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise FloatingPointError('Nonfinite higher-precision GP likelihood')
        return value, gradient


class _DecimalLikelihood:
    """Portable fallback when NumPy has no extended floating-point type."""

    def __init__(self, x, y, alpha):
        with localcontext() as context:
            context.prec = 44
            rows = [[Decimal.from_float(float(v)) for v in row] for row in x]
            self.distances = [[tuple((a - b) ** 2 for a, b in zip(row, previous))
                               for previous in rows[:i]] for i, row in enumerate(rows)]
        self.y = [Decimal.from_float(float(v)) for v in y]
        self.noise = [Decimal.from_float(float(v)) for v in
                      np.broadcast_to(np.asarray(alpha), (len(x),))]
        self.offset = None

    def __call__(self, theta):
        with localcontext() as context:
            context.prec = 44
            theta = [Decimal.from_float(float(v)) for v in theta]
            amplitude, bias = theta[0].exp(), theta[-1].exp()
            weights = [5 * (-2 * v).exp() for v in theta[1:-1]]
            lower, whitened, kernels = [], [], []
            for distances, target, noise in zip(self.distances, self.y, self.noise):
                row, kernel_row = [], []
                for j, distance in enumerate(distances):
                    radius2 = sum(a * b for a, b in zip(weights, distance))
                    radius = radius2.sqrt()
                    decay = (-radius).exp()
                    matern = (1 + radius + radius2 / 3) * decay
                    covariance = amplitude * matern + bias
                    previous = lower[j]
                    row.append((covariance - sum(a*b for a, b in zip(row, previous))) / previous[-1])
                    kernel_row.append((matern, (1 + radius) * decay / 3, distance))
                pivot = (amplitude + bias + noise - sum(v*v for v in row)).sqrt()
                whitened.append((target - sum(a*b for a, b in zip(row, whitened))) / pivot)
                row.append(pivot)
                lower.append(row)
                kernels.append(kernel_row)
            n = len(self.y)
            coefficients = [Decimal(0)] * n
            for i in range(n-1, -1, -1):
                coefficients[i] = (whitened[i] - sum(lower[k][i] * coefficients[k]
                                                      for k in range(i+1, n))) / lower[i][i]
            inverse_lower = []
            for i in range(n):
                row = [Decimal(0)] * n
                for j in range(i):
                    row[j] = -sum(lower[i][k] * inverse_lower[k][j]
                                  for k in range(j, i)) / lower[i][i]
                row[i] = 1 / lower[i][i]
                inverse_lower.append(row)
            gradient = [Decimal(0)] * len(theta)
            for i in range(n):
                for j in range(i+1):
                    inverse = sum(inverse_lower[k][i] * inverse_lower[k][j] for k in range(i, n))
                    factor = (inverse - coefficients[i] * coefficients[j]) / (2 if i == j else 1)
                    if i == j:
                        gradient[0] += factor * amplitude
                        gradient[-1] += factor * bias
                    else:
                        matern, common, distance = kernels[i][j]
                        gradient[0] += factor * amplitude * matern
                        gradient[-1] += factor * bias
                        for axis in range(len(weights)):
                            gradient[axis+1] += factor * amplitude * common * weights[axis] * distance[axis]
            value = sum(v*v for v in whitened) / 2 + sum(row[-1].ln() for row in lower)
            if self.offset is None:
                self.offset = value
            return float(value-self.offset), np.asarray([float(v) for v in gradient])


def _refine(objective, theta, bounds):
    """Return a checked solution and its method; never trust status alone."""
    initial_value, initial_gradient = objective(theta)
    initial_norm = _projected_norm(theta, initial_gradient, bounds)
    if initial_norm <= GTOL:
        return theta, initial_norm, 'verified_native'
    result = minimize(objective, theta, method='L-BFGS-B', jac=True, bounds=bounds,
                      options={'gtol': GTOL, 'ftol': 0.})
    value, gradient = objective(result.x)
    norm = _projected_norm(result.x, gradient, bounds)
    if norm > GTOL:
        candidate = _polish(objective, result.x, bounds)
        if candidate is not None:
            result.x = np.asarray(candidate['theta'])
            value, gradient = objective(result.x)
            norm = _projected_norm(result.x, gradient, bounds)
    if norm <= GTOL and value <= initial_value:
        return result.x, norm, 'high_precision'
    return None, norm, 'unresolved'


def projected_matern52_gp(n_var, n_obj):
    """Build a GP that verifies or repairs each fitted objective independently."""
    model = GaussianProcess(n_var, n_obj)
    records = []
    extended = np.finfo(np.longdouble).eps < np.finfo(np.float64).eps
    for index, gp in enumerate(model.gps):
        def optimize(objective, initial, bounds, gp=gp, index=index):
            native = minimize(objective, initial, method='L-BFGS-B', jac=True, bounds=bounds)
            bounds = np.asarray(bounds)
            record = dict(objective=index, native_status=int(native.status),
                          native_success=bool(native.success), native_message=str(native.message),
                          native_theta=np.asarray(native.x).tolist())
            records.append(record)
            if not np.isfinite(native.x).all():
                raise RuntimeError('GP optimizer returned nonfinite parameters')
            args = gp.X_train_, np.asarray(gp.y_train_).reshape(-1), gp.alpha
            candidate = None
            if extended:
                try:
                    precise = _ExtendedLikelihood(*args)
                    _, native_gradient = precise(native.x)
                    record['native_projected_gradient'] = _projected_norm(native.x, native_gradient, bounds)
                    candidate, norm, method = _refine(precise, native.x, bounds)
                    record.update(extended_projected_gradient=float(norm), extended_result=method)
                except (FloatingPointError, ValueError, np.linalg.LinAlgError) as error:
                    record['extended_error'] = str(error)
            if candidate is None:
                try:
                    precise = _DecimalLikelihood(*args)
                    if 'native_projected_gradient' not in record:
                        _, native_gradient = precise(native.x)
                        record['native_projected_gradient'] = _projected_norm(native.x, native_gradient, bounds)
                    candidate, norm, method = _refine(precise, native.x, bounds)
                except (ArithmeticError, FloatingPointError, ValueError) as error:
                    raise RuntimeError(f'High-precision GP recovery failed: {error}') from error
                record.update(decimal_projected_gradient=float(norm), decimal_result=method)
            if candidate is None:
                raise RuntimeError('GP recovery did not meet the projected-gradient tolerance')
            record.update(final_projected_gradient=float(norm), result=method,
                          final_theta=np.asarray(candidate).tolist(),
                          theta_changed=not np.array_equal(candidate, native.x))
            # The score belongs to the returned theta even after a failed search.
            return candidate, objective(candidate, eval_gradient=False)

        gp.optimizer = optimize
    return model, records
