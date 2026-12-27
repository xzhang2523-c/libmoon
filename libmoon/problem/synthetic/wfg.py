"""WFG toolkit problems, using the physical [0, 2i] decision coordinates.

Huband et al., IEEE TEC 10 (2006), doi:10.1109/TEVC.2005.861417.
"""

import math

import numpy as np

from ._shapes import ContinuousProblem, check_count, directions, join, like, products, simplex


def _linear(y, xp):
    return abs(y - 0.35) / xp.where(y <= 0.35, like(y, 0.35), like(y, 0.65))


def _deceptive(y, xp):
    distance = abs(y - 0.35)
    outside = 1 - 0.95 * (distance - 0.001) / xp.where(y < 0.35, like(y, 0.349), like(y, 0.649))
    return xp.where(distance <= 0.001, distance / 0.001, outside)


def _multi(y, b, xp):
    t = _linear(y, xp)
    return (1 + xp.cos(61 * math.pi * (1 - t)) + b * t**2) / (b + 2)


def _bias(y, u, xp):
    # Piecewise linear exponent through (0,.02), (.5,1), (1,50).
    return y ** xp.where(u <= 0.5, 0.02 + 1.96 * u, 1 + 98 * (u - 0.5))


def _nonsep(group):
    """Full-block r_nonsep: each unordered pair occurs twice."""
    n = group.shape[1]
    h = (n + 1) // 2
    total = group.sum(axis=1)
    for i in range(n - 1):
        total = total + 2 * abs(group[:, i + 1 :] - group[:, i : i + 1]).sum(axis=1)
    return total / (h * (1 + 2 * (n - h)))


def _shape(pos, kind, xp):
    if kind == 3:
        return simplex(pos, xp)
    theta = pos * (math.pi / 2)
    if kind >= 4:
        return products(xp.sin(theta), xp.sin((1 - pos) * (math.pi / 2)), xp)
    convex = products(1 - xp.cos(theta), 1 - xp.sin(theta), xp)
    t = pos[:, :1]
    if kind == 1:
        # At t=1 the analytic value is zero, despite sin(10*pi) roundoff.
        last = xp.where(t == 1, xp.zeros_like(t), 1 - t + xp.sin(10 * math.pi * t) / (10 * math.pi))
    else:
        last = 1 - t * xp.cos(5 * math.pi * t) ** 2
    return join(xp, convex[:, :-1], last)


def _wfg2_positions(n):
    # Keep each interval where t*cos(5*pi*t)^2 sets a new record.
    def score(t):
        return t * math.cos(5 * math.pi * t) ** 2

    def root(fn, lo, hi):
        for _ in range(55):
            mid = (lo + hi) / 2
            if fn(mid) > 0:
                hi = mid
            else:
                lo = mid
        return hi

    segments = []
    record = 0
    for j in range(6):
        peak = j / 5
        left = root(lambda t: score(t) - record, peak - 0.1, peak) + 1e-12 if j else 0
        right = (
            root(lambda t: 10 * math.pi * t * math.tan(5 * math.pi * t) - 1, peak, peak + 0.1)
            if j < 5
            else 1
        )
        segments.append((left, right))
        record = score(right)
    s = np.linspace(0, 6, n)
    i = np.minimum(s.astype(int), 5)
    lo, hi = np.asarray(segments)[i].T
    return lo + (hi - lo) * (s - i)


class _WFG(ContinuousProblem):
    def __init__(self, n_var=None, n_obj=3, *, k=None):
        if type(n_obj) is not int or n_obj < 2:
            raise ValueError("WFG requires at least two objectives")
        if k is None:
            k = 4 if n_obj == 2 else 2 * (n_obj - 1)
        if type(k) is not int or k < 1 or k % (n_obj - 1):
            raise ValueError("k must be a positive multiple of n_obj - 1")
        if n_var is None:
            n_var = k + 20
        if type(n_var) is not int or n_var <= k:
            raise ValueError("WFG requires n_var > k")
        if self.kind in (2, 3) and (n_var - k) % 2:
            raise ValueError("WFG2 and WFG3 require an even number of distance variables")
        super().__init__(n_var, n_obj, np.zeros(n_var), 2.0 * np.arange(1, n_var + 1))
        self.k = k
        self.scales = 2.0 * np.arange(1, n_obj + 1)
        self.problem_name = type(self).__name__
        self.gradient_lbound = np.full(n_var, 1e-7)

    def _transform(self, y, xp):
        k, kind = self.k, self.kind
        if kind in (7, 9):
            stop = k if kind == 7 else self.n_var - 1
            u = xp.stack([y[:, i + 1 :].mean(axis=1) for i in range(stop)], axis=1)
            y = join(xp, _bias(y[:, :stop], u, xp), y[:, stop:])
        if kind == 8:
            u = xp.stack([y[:, :i].mean(axis=1) for i in range(k, self.n_var)], axis=1)
            y = join(xp, y[:, :k], _bias(y[:, k:], u, xp))
        if kind == 4:
            return _multi(y, 10, xp)
        if kind == 5:
            return _deceptive(y, xp)
        if kind == 9:
            return join(xp, _deceptive(y[:, :k], xp), _multi(y[:, k:], 95, xp))
        tail = _linear(y[:, k:], xp)
        if kind == 1:
            flat = xp.where(
                tail < 0.75,
                0.8 * tail / 0.75,
                xp.where(tail > 0.85, 0.8 + 0.2 * (tail - 0.85) / 0.15, 0.8),
            )
            return join(xp, y[:, :k], flat) ** 0.02
        if kind in (2, 3):
            a, b = tail[:, ::2], tail[:, 1::2]
            tail = (a + b + 2 * abs(a - b)) / 3
        return join(xp, y[:, :k], tail)

    def _evaluate(self, x, xp):
        t = self._transform(x / like(x, self.ubound), xp)
        width = self.k // (self.n_obj - 1)
        edges = [*range(0, self.k + 1, width), t.shape[1]]
        reduced = []
        for lo, hi in zip(edges, edges[1:]):
            group = t[:, lo:hi]
            if self.kind == 1:
                w = like(x, self.ubound[lo:hi])
                val = (group * w).sum(axis=1) / w.sum()
            elif self.kind in (6, 9):
                val = _nonsep(group)
            else:
                val = group.mean(axis=1)
            reduced.append(val)
        pos, dist = xp.stack(reduced[:-1], axis=1), reduced[-1][:, None]
        if self.kind == 3:
            pos = join(xp, pos[:, :1], 0.5 + dist * (pos[:, 1:] - 0.5))
        return dist + like(x, self.scales) * _shape(pos, self.kind, xp)

    def get_pf(self, n_points=100, *, seed=0):
        check_count(n_points)
        if self.kind >= 4:
            return self.scales * directions(n_points, self.n_obj, seed)
        pos = np.random.default_rng(seed).random((n_points, self.n_obj - 1))
        pos[:, 0] = np.linspace(0, 1, n_points)
        if self.kind == 2:
            pos[:, 0] = _wfg2_positions(n_points)
        if self.kind == 3:
            pos[:, 1:] = 0.5
        return self.scales * _shape(pos, self.kind, np)


class WFG1(_WFG):
    kind = 1


class WFG2(_WFG):
    kind = 2


class WFG3(_WFG):
    kind = 3


class WFG4(_WFG):
    kind = 4


class WFG5(_WFG):
    kind = 5


class WFG6(_WFG):
    kind = 6


class WFG7(_WFG):
    kind = 7


class WFG8(_WFG):
    kind = 8


class WFG9(_WFG):
    kind = 9
