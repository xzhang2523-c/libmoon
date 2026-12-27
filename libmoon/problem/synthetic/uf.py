"""Unconstrained CEC 2009 problems (UF1–UF10), using one-based variable groups."""

from math import pi

import numpy as np

from ._shapes import ContinuousProblem, check_count, directions, like, spherical


class _UF(ContinuousProblem):
    def __init__(self, n_var=30):
        m = 2 if self.kind < 8 else 3
        if type(n_var) is not int or n_var < 2 * m - 1:
            raise ValueError(f"UF{self.kind} requires at least {2 * m - 1} variables")
        radius = 2 if self.kind == 4 or m == 3 else 1
        lo = np.full(n_var, -float(radius))
        hi = -lo
        lo[: m - 1], hi[: m - 1] = 0.0, 1.0
        if self.kind == 3:
            lo.fill(0.0)
        super().__init__(n_var, m, lo, hi)
        self.problem_name = f"UF{self.kind}"
        if self.kind in (1, 2, 3, 7):
            self.gradient_lbound = lo.copy()
            self.gradient_lbound[0] = 1e-7

    def _evaluate(self, x, xp):
        j = like(x, np.arange(self.n_obj, self.n_var + 1))
        t = x[:, :1]
        if self.n_obj == 3:
            v = x[:, 1:2]
            errors = x[:, 2:] - 2 * v * xp.sin(2 * pi * t + pi * j / self.n_var)
            cost = errors**2
            if self.kind == 10:
                cost = 4 * cost + 2 * xp.sin(4 * pi * errors) ** 2
            penalty = xp.stack([2 * cost[:, i::3].mean(axis=1) for i in (1, 2, 0)], axis=1)
            if self.kind == 9:
                a, b = x[:, 0], x[:, 1]
                offset = 1.1 * (1 - 4 * (2 * a - 1) ** 2)
                h = xp.where(offset > 0, offset, 0) / 2
                base = xp.stack(((h + a) * b, (h + 1 - a) * b, 1 - b), axis=1)
            else:
                base = spherical(x[:, :2], xp)
            return base + penalty

        angle = 6 * pi * t + pi * j / self.n_var
        target = xp.sin(angle)
        if self.kind == 2:
            amp = 0.3 * t**2 * xp.cos(4 * angle) + 0.6 * t
            target = amp * xp.where(j % 2 == 1, xp.cos(angle), target)
        elif self.kind == 3:
            target = t ** (0.5 + 1.5 * (j - 2) / (self.n_var - 2))
        errors = x[:, 1:] - target
        penalties = []
        for i in (1, 0):
            r = errors[:, i::2]
            if self.kind in (3, 6):
                prod = xp.cos(20 * pi * r / xp.sqrt(j[i::2])).prod(axis=1)
                penalty = (4 * (r**2).sum(axis=1) + 2 * (1 - prod)) / r.shape[1]
            elif self.kind == 4:
                penalty = (abs(r) / (1 + xp.exp(2 * abs(r)))).mean(axis=1)
            elif self.kind == 5:
                penalty = (2 * r**2 + 2 * xp.sin(2 * pi * r) ** 2).mean(axis=1)
            else:
                penalty = (r**2).mean(axis=1)
            penalties.append(2 * penalty)
        a = x[:, 0]
        if self.kind <= 3:
            b = 1 - xp.sqrt(a)
        elif self.kind == 4:
            b = 1 - a**2
        else:
            if self.kind == 7:
                a = a**0.2
            b = 1 - a
            if self.kind == 5:
                h = 0.15 * abs(xp.sin(20 * pi * a))
            elif self.kind == 6:
                wave = 0.7 * xp.sin(4 * pi * a)
                h = xp.where(wave > 0, wave, 0)
            else:
                h = 0
            a, b = a + h, b + h
        return xp.stack((a + penalties[0], b + penalties[1]), axis=1)

    def get_pf(self, n_points=100, *, seed=0):
        check_count(n_points)
        if self.kind in (8, 10):
            return directions(n_points, 3, seed)
        if self.kind == 9:
            a, b = np.random.default_rng(seed).random((2, n_points))
            a = 0.5 * a + 0.5 * (a > 0.5)
            return np.column_stack((a * b, (1 - a) * b, 1 - b))
        t = np.linspace(0, 1, n_points)
        if self.kind == 5:
            t = np.rint(np.linspace(0, 20, min(n_points, 21))) / 20
        elif self.kind == 6:
            n = (n_points - 1) // 2
            t = np.r_[0.0, np.linspace(0.25, 0.5, n), np.linspace(0.75, 1, n_points - n - 1)]
        f = np.sqrt(t) if self.kind <= 3 else t**2 if self.kind == 4 else t
        return np.column_stack((t, 1 - f))


class UF1(_UF):
    kind = 1


class UF2(_UF):
    kind = 2


class UF3(_UF):
    kind = 3


class UF4(_UF):
    kind = 4


class UF5(_UF):
    kind = 5


class UF6(_UF):
    kind = 6


class UF7(_UF):
    kind = 7


class UF8(_UF):
    kind = 8


class UF9(_UF):
    kind = 9


class UF10(_UF):
    kind = 10
