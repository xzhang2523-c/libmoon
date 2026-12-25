"""Stable arithmetic for the upstream PG-MORL hyperbolic performance model."""
from types import MethodType
import numpy as np
from scipy.optimize import least_squares


def hyperbolic_value(parameters, x):
    A, a, b, c = parameters
    x = np.asarray(x, dtype=np.float64)
    return A * np.tanh(.5 * a * (x-b)) + c


def hyperbolic_residual(parameters, x, y, weights):
    return (hyperbolic_value(parameters, x) - np.asarray(y, dtype=np.float64)) * weights


def hyperbolic_jacobian(parameters, x, y, weights):
    A, a, b, _ = parameters
    x = np.asarray(x, dtype=np.float64)
    z = a * (x-b)
    decay = np.exp(-np.abs(z))
    # d/dz [(exp(z)-1)/(exp(z)+1)], retaining small positive tails.
    slope = 2 * decay / (1+decay)**2
    return np.column_stack([np.tanh(.5*z), A*(x-b)*slope,
                            -A*a*slope, np.ones_like(x)]) * weights[:, None]


def _build_model_and_predict(self, training_weights, training_deltas,
                             training_next_perfs, current_dim, current_eval,
                             weight_candidate, sigma):
    train_x, train_y, weights = [], [], []
    for index in range(len(training_weights)):
        train_x.append(training_weights[index][current_dim])
        train_y.append(training_deltas[index][current_dim])
        diff = np.abs(training_next_perfs[index] - current_eval)
        distance = np.linalg.norm(diff / np.abs(current_eval))
        weights.append(np.exp(-((distance/sigma)**2)/2.))
    # Keep the author's data, bound construction, initial guess, loss and
    # optimizer defaults. Only the function/Jacobian arithmetic is replaced.
    raw_y = np.asarray(train_y)
    amplitude_bound = np.clip(np.max(raw_y)-np.min(raw_y), 1., 500.)
    x, y, w = (np.asarray(v, dtype=np.float64) for v in (train_x, train_y, weights))
    fitted = least_squares(hyperbolic_residual, np.ones(4), loss='soft_l1',
        f_scale=self.f_scale, args=(x, y, w), jac=hyperbolic_jacobian,
        bounds=([0, .1, -5., -500.], [amplitude_bound, 20., 5., 500.]))
    return hyperbolic_value(fitted.x, weight_candidate[current_dim])


def stabilize_predictor(predictor):
    name = '_' + type(predictor).__name__ + '__build_model_and_predict'
    if not hasattr(predictor, name):
        raise ValueError('Unsupported upstream PG-MORL predictor contract')
    setattr(predictor, name, MethodType(_build_model_and_predict, predictor))
