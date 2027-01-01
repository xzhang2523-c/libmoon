"""DTLZ1–7, with arbitrary objective counts and differentiable Torch evaluation."""
import numpy as np
import torch
from .mop import BaseMOP


class _DTLZ(BaseMOP):
    kind = 0

    def __init__(self, n_var=30, n_obj=3, lbound=None, ubound=None):
        if not isinstance(n_obj, int) or not isinstance(n_var, int) or not 2 <= n_obj <= n_var:
            raise ValueError("DTLZ requires integer n_var >= n_obj >= 2")
        lower = np.zeros(n_var) if lbound is None else np.asarray(lbound).copy()
        upper = np.ones(n_var) if ubound is None else np.asarray(ubound).copy()
        if lower.shape != (n_var,) or upper.shape != (n_var,) or np.any(lower >= upper):
            raise ValueError("Bounds must have n_var entries and lower < upper")
        super().__init__(n_var, n_obj, lower, upper)
        self.problem_name = f"DTLZ{self.kind}"

    def _evaluate(self, x, xp):
        if x.ndim != 2 or x.shape[1] != self.n_var:
            raise ValueError("Expected a matrix with n_var columns")
        tail = x[:, self.n_obj - 1:] - 0.5
        g = (tail ** 2).sum(axis=1)
        if self.kind in (1, 3):
            # 1 - cos(2a) = 2 sin(a)^2 avoids cancellation near g=0.
            g = 100 * (tail ** 2 + 2 * xp.sin(10 * np.pi * tail) ** 2).sum(axis=1)
        angles = x[:, :self.n_obj - 1] ** getattr(self, "alpha", 1) * (np.pi / 2)
        values = []
        for i in range(self.n_obj):
            value = (1 + g) * (0.5 if self.kind == 1 else 1)
            for j in range(self.n_obj - i - 1):
                if self.kind == 1:
                    factor = x[:, j]
                elif self.kind == 3:
                    # Evaluate the small complementary angle before rounding pi/2.
                    factor = xp.sin((1 - x[:, j]) * (np.pi / 2))
                else:
                    factor = xp.cos(angles[:, j])
                value = value * factor
            if i:
                j = self.n_obj - i - 1
                value = value * (1 - x[:, j] if self.kind == 1 else xp.sin(angles[:, j]))
            values.append(value)
        return xp.stack(values, axis=1)

    def _evaluate_torch(self, x):
        return self._evaluate(x, torch)

    def _evaluate_numpy(self, x):
        return self._evaluate(x, np)


    def get_pf(self, n_points=100, *, seed=0):
        from ._shapes import directions
        m = self.n_obj
        if self.kind == 1:
            if type(n_points) is not int or n_points < m:
                raise ValueError("Request at least n_obj reference points")
            rest = np.random.default_rng(seed).dirichlet(np.ones(m), n_points - m)
            return 0.5 * np.vstack((np.eye(m), rest))
        return directions(n_points, m, seed)


class DTLZ1(_DTLZ):
    independent_rows = True
    kind = 1


class DTLZ2(_DTLZ):
    independent_rows = True
    kind = 2


class DTLZ3(_DTLZ):
    independent_rows = True
    kind = 3


class DTLZ4(_DTLZ):
    independent_rows = True
    kind = 4

    def __init__(self, n_var=30, n_obj=3, lbound=None, ubound=None, alpha=100):
        super().__init__(n_var, n_obj, lbound, ubound)
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be positive and finite")
        self.alpha = alpha


class DTLZ5(_DTLZ):
    """DTLZ5 and DTLZ6 collapse the optimal angular coordinates onto a curve."""
    independent_rows = True

    kind = 5

    def __init__(self, n_var=None, n_obj=3):
        super().__init__(n_obj + (19 if self.kind == 7 else 9) if n_var is None else n_var, n_obj)
        if self.kind == 6:
            self.gradient_lbound = self.lbound.copy()
            self.gradient_lbound[n_obj-1:] = 1e-8

    def _evaluate(self, x, xp):
        from ._shapes import degenerate_angles, disconnected, spherical
        if x.ndim != 2 or x.shape[1] != self.n_var:
            raise ValueError("Expected a matrix with n_var columns")
        u, tail = x[:, :self.n_obj-1], x[:, self.n_obj-1:]
        if self.kind == 7:
            return disconnected(u, 1 + 9 * tail.mean(axis=1), xp)
        g = ((tail - 0.5)**2 if self.kind == 5 else tail**0.1).sum(axis=1)[:, None]
        return (1 + g) * spherical(degenerate_angles(u, g, xp), xp)

    def get_pf(self, n_points=100, *, seed=0):
        from ._shapes import dtlz_front
        return dtlz_front(self.kind, n_points, self.n_obj, seed)


class DTLZ6(DTLZ5):
    independent_rows = True
    kind = 6


class DTLZ7(DTLZ5):
    independent_rows = True
    kind = 7
