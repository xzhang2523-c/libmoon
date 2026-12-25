"""MaF1 (inverted simplex); scale=0.5 reproduces the old LibMOON scaling.

Definition checked against PlatEMO Problems/Multi-objective optimization/MaF/MaF1.m.
"""
import numpy as np
import torch
from .dtlz import _DTLZ


class MAF1(_DTLZ):
    def __init__(self, n_var=30, n_obj=3, lbound=None, ubound=None, scale=1.0):
        super().__init__(n_var, n_obj, lbound, ubound)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('scale must be positive and finite')
        self.scale = scale
        self.problem_name = 'MAF1'

    def _evaluate(self, x, xp):
        if x.ndim != 2 or x.shape[1] != self.n_var:
            raise ValueError('Expected a matrix with n_var columns')
        g = ((x[:, self.n_obj - 1:] - 0.5) ** 2).sum(axis=1)
        result = []
        for i in range(self.n_obj):
            simplex_coordinate = g * 0 + 1
            for j in range(self.n_obj - i - 1):
                simplex_coordinate = simplex_coordinate * x[:, j]
            if i:
                simplex_coordinate = simplex_coordinate * (1 - x[:, self.n_obj - i - 1])
            result.append(self.scale * (1 + g) * (1 - simplex_coordinate))
        return xp.stack(result, axis=1)

    def get_pf(self, n_points=100):
        """Return deterministic samples of the front; this is not an IGD protocol."""
        if n_points < self.n_obj:
            raise ValueError('n_points must be >= n_obj to include the vertices')
        simplex = np.vstack((np.eye(self.n_obj), np.random.default_rng(0).dirichlet(
            np.ones(self.n_obj), n_points - self.n_obj)))
        return self.scale * (1 - simplex)
