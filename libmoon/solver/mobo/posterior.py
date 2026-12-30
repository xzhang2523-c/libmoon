"""Independent, standardized Matérn models for bounded BO on the unit cube."""
from time import perf_counter

import numpy as np
from scipy.linalg import cho_solve
from scipy.stats import qmc

from .osd_gp import Matern52


def options(values, **defaults):
    if values is not None:
        if not isinstance(values, dict) or values.keys() - defaults.keys():
            raise ValueError("Unknown solver options")
        defaults.update(values)
    for key, value in defaults.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    return defaults


def sobol(n, dim, rng):
    sampler = qmc.Sobol(dim, scramble=True, seed=int(rng.integers(2**31)))
    return sampler.random_base2((n - 1).bit_length())[:n]


class Posterior:
    """Fit once per real batch. Keep acquisition values in objective units."""

    def __init__(self, x, y, fit_maxiter):
        start = perf_counter()
        self.center = y.mean(axis=0)
        self.scale = y.std(axis=0)
        self.scale[self.scale < 1e-12] = 1.
        targets = (y - self.center) / self.scale
        self.models = [Matern52(x, t, fit_maxiter) for t in targets.T]
        self.stats = dict(fit_seconds=perf_counter() - start,
                          unconverged_fits=sum(not gp.converged for gp in self.models))

    def moments(self, points):
        means, stds = [], []
        for gp in self.models:
            cross = gp._kernel(points)
            weights = cho_solve(gp.factor, cross.T, check_finite=False)
            variance = gp.signal - np.einsum("ij,ji->i", cross, weights)
            means.append(gp.mean + cross @ gp.weights)
            stds.append(np.sqrt(np.maximum(variance, 1e-9)))
        return (self.center + self.scale * np.column_stack(means),
                self.scale * np.column_stack(stds))
