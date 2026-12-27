"""MaF1–15. MaF1 scale=0.5 reproduces the old LibMOON scaling.

See docs/PROBLEM_CATALOG.md for the variants and decision dimensions.
"""

import numpy as np
from .dtlz import _DTLZ
from ._shapes import (
    ContinuousProblem,
    check_count,
    degenerate_angles,
    directions,
    disconnected,
    dtlz_front,
    join,
    like,
    simplex,
    spherical,
)
from .wfg import WFG1, WFG2, WFG9


class MAF1(_DTLZ):
    def __init__(self, n_var=30, n_obj=3, lbound=None, ubound=None, scale=1.0):
        super().__init__(n_var, n_obj, lbound, ubound)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("scale must be positive and finite")
        self.scale = scale
        self.problem_name = "MAF1"

    def _evaluate(self, x, xp):
        if x.ndim != 2 or x.shape[1] != self.n_var:
            raise ValueError("Expected a matrix with n_var columns")
        g = ((x[:, self.n_obj - 1 :] - 0.5) ** 2).sum(axis=1)
        result = []
        for i in range(self.n_obj):
            simplex_coordinate = g * 0 + 1
            for j in range(self.n_obj - i - 1):
                simplex_coordinate = simplex_coordinate * x[:, j]
            if i:
                simplex_coordinate = simplex_coordinate * (1 - x[:, self.n_obj - i - 1])
            result.append(self.scale * (1 + g) * (1 - simplex_coordinate))
        return xp.stack(result, axis=1)

    def get_pf(self, n_points=100, *, seed=0):
        """Return deterministic samples of the front; this is not an IGD protocol."""
        if n_points < self.n_obj:
            raise ValueError("n_points must be >= n_obj to include the vertices")
        simplex = np.vstack(
            (
                np.eye(self.n_obj),
                np.random.default_rng(seed).dirichlet(np.ones(self.n_obj), n_points - self.n_obj),
            )
        )
        return self.scale * (1 - simplex)


class _Angular(ContinuousProblem):
    """MaF2–7. We use the PlatEMO conventions for MaF5 and MaF6."""

    def __init__(self, n_var=None, n_obj=3):
        if type(n_obj) is not int or n_obj < 2:
            raise ValueError("Expected at least two objectives")
        if n_var is None:
            n_var = n_obj + (19 if self.kind == 7 else 9)
        if type(n_var) is not int or n_var < n_obj:
            raise ValueError("Expected n_var >= n_obj")
        super().__init__(n_var, n_obj, np.zeros(n_var), np.ones(n_var))
        self.problem_name = type(self).__name__
        if self.kind in (4, 5):
            powers = np.arange(1, n_obj + 1)
            self.scale = 2.0 ** (powers if self.kind == 4 else powers[::-1])

    def _evaluate(self, x, xp):
        m = self.n_obj
        u = x[:, : m - 1]
        if self.kind == 7:
            return disconnected(u, 1 + 9 * x[:, m - 1 :].mean(axis=1), xp)
        tail = x[:, m - 1 :] - 0.5
        if self.kind == 2:
            # Assign the remainder to the final objective, including when D-M+1 < M.
            width = tail.shape[1] // m
            g = xp.stack(
                [
                    (tail[:, i * width : (i + 1) * width if i < m - 1 else None] ** 2).sum(axis=1)
                    for i in range(m)
                ],
                axis=1,
            )
            return (1 + g / 4) * spherical(0.25 + 0.5 * u, xp)
        if self.kind in (3, 4):
            g = 100 * (tail**2 + 2 * xp.sin(10 * np.pi * tail) ** 2).sum(axis=1)[:, None]
            shape = spherical(u, xp)
            if self.kind == 3:
                f = (1 + g) * shape
                return join(xp, f[:, :-1] ** 4, f[:, -1:] ** 2)
            return (1 + g) * (1 - shape) * like(x, self.scale)
        g = (tail**2).sum(axis=1)[:, None]
        if self.kind == 5:
            return (1 + g) * spherical(u**100, xp) * like(x, self.scale)
        return (1 + 100 * g) * spherical(degenerate_angles(u, g, xp), xp)

    def get_pf(self, n_points=100, *, seed=0):
        check_count(n_points)
        if self.kind == 2:
            u = np.random.default_rng(seed).uniform(0.25, 0.75, (n_points, self.n_obj - 1))
            return spherical(u, np)
        if self.kind in (6, 7):
            return dtlz_front(self.kind, n_points, self.n_obj, seed)
        shape = directions(n_points, self.n_obj, seed)
        if self.kind == 3:
            return np.column_stack((shape[:, :-1] ** 4, shape[:, -1] ** 2))
        return self.scale * (1 - shape if self.kind == 4 else shape)


class MAF2(_Angular):
    kind = 2


class MAF3(_Angular):
    kind = 3


class MAF4(_Angular):
    kind = 4


class MAF5(_Angular):
    kind = 5


class MAF6(_Angular):
    kind = 6


class MAF7(_Angular):
    kind = 7


class MAF8(ContinuousProblem):
    """Euclidean distances to vertices of a regular polygon in two variables."""

    def __init__(self, n_var=None, n_obj=10):
        if type(n_obj) is not int or n_obj < 3 or n_var not in (None, 2):
            raise ValueError("MaF8 and MaF9 require two variables and at least three objectives")
        super().__init__(2, n_obj, -np.full(2, 1e4), np.full(2, 1e4))
        self.problem_name = type(self).__name__
        theta = 2 * np.pi * np.arange(1, n_obj + 1) / n_obj
        self.vertices = np.column_stack((np.sin(theta), np.cos(theta)))

    def _evaluate(self, x, xp):
        return xp.linalg.norm(x[:, None, :] - like(x, self.vertices), axis=2)

    def get_pf(self, n_points=100, *, seed=0):
        check_count(n_points)
        if n_points < self.n_obj:
            raise ValueError("Request at least n_obj points")
        rng = np.random.default_rng(seed)
        i = rng.integers(self.n_obj, size=n_points - self.n_obj)
        bary = rng.dirichlet(np.ones(3), len(i))
        points = bary[:, :1] * self.vertices[i] + bary[:, 1:2] * self.vertices[i - 1]
        return self.evaluate(np.vstack((self.vertices, points)))


def _in_polygon(x, vertices):
    """Ray crossing with inclusive edges for the MaF9 repair operator."""
    inside = np.zeros(len(x), dtype=bool)
    boundary = inside.copy()
    for i, a in enumerate(vertices):
        b = vertices[i - 1]
        rel = x - a
        dx, dy = b - a
        cross = rel[:, 0] * dy - rel[:, 1] * dx
        boundary |= (abs(cross) < 1e-11) & (((x - b) * rel).sum(axis=1) <= 1e-11)
        if dy:
            inside ^= ((a[1] > x[:, 1]) != (b[1] > x[:, 1])) & (cross / dy < 0)
    return inside | boundary


class MAF9(MAF8):
    """Distances to supporting lines. Repair is a separate decision-space operation."""

    def __init__(self, n_var=None, n_obj=10):
        super().__init__(n_var, n_obj)
        self.normals = self.vertices + np.roll(self.vertices, -1, axis=0)
        self.normals /= np.linalg.norm(self.normals, axis=1, keepdims=True)
        self.apothem = np.cos(np.pi / n_obj)

    def _evaluate(self, x, xp):
        return abs(x @ like(x, self.normals).T - self.apothem)

    def invalid_mask(self, x):
        """Detect the extra polygons outside the central feasible polygon."""
        points = np.atleast_2d(np.asarray(x, dtype=float))
        mask = np.zeros(len(points), dtype=bool)
        m = self.n_obj
        for span in range(1, (m - 1) // 2):
            for start in range(m):
                ends = self.normals[[start - 1, (start + span) % m]]
                intersection = np.linalg.solve(ends, np.full(2, self.apothem))
                arc = self.vertices[np.arange(start, start + span + 1) % m]
                mask |= _in_polygon(points, np.vstack((arc, 2 * intersection - arc)))
        return mask & ~_in_polygon(points, self.vertices)

    def repair(self, x, *, seed=0):
        """Resample invalid rows of a NumPy decision matrix before evaluation."""
        out = np.atleast_2d(np.array(x, dtype=float, copy=True))
        self._check(out)
        rng = np.random.default_rng(seed)
        bad = np.flatnonzero(self.invalid_mask(out))
        while len(bad):
            out[bad] = rng.uniform(self.lbound, self.ubound, (len(bad), 2))
            bad = bad[self.invalid_mask(out[bad])]
        return out


class MAF10(WFG1):
    def __init__(self, n_var=None, n_obj=3):
        super().__init__(n_obj + 9 if n_var is None else n_var, n_obj, k=n_obj - 1)


class MAF11(WFG2):
    def __init__(self, n_var=None, n_obj=3):
        super().__init__(n_obj + 9 if n_var is None else n_var, n_obj, k=n_obj - 1)


class MAF12(WFG9):
    def __init__(self, n_var=None, n_obj=3):
        super().__init__(n_obj + 9 if n_var is None else n_var, n_obj, k=n_obj - 1)


class MAF13(ContinuousProblem):
    problem_name = "MAF13"

    def __init__(self, n_var=None, n_obj=3):
        if n_var is None:
            n_var = 5
        if type(n_var) is not int or n_var < 5 or type(n_obj) is not int or n_obj < 3:
            raise ValueError("MaF13 requires at least five variables and three objectives")
        super().__init__(
            n_var,
            n_obj,
            np.r_[0.0, 0.0, np.full(n_var - 2, -2.0)],
            np.r_[1.0, 1.0, np.full(n_var - 2, 2.0)],
        )

    def _extend(self, f, extra, xp):
        if self.n_obj == 3:
            return f
        last = f[:, 0] ** 2 + f[:, 1] ** 10 + f[:, 2] ** 10 + extra
        return join(xp, f, xp.stack([last] * (self.n_obj - 3), axis=1))

    def _evaluate(self, x, xp):
        j = like(x, np.arange(3, self.n_var + 1))
        cost = (
            x[:, 2:] - 2 * x[:, 1:2] * xp.sin(2 * np.pi * x[:, :1] + np.pi * j / self.n_var)
        ) ** 2
        penalty = xp.stack([2 * cost[:, i::3].mean(axis=1) for i in (1, 2, 0)], axis=1)
        f = spherical(x[:, :2], xp)[:, [2, 1, 0]] + penalty
        return self._extend(f, 2 * cost[:, 1:].mean(axis=1), xp)

    def get_pf(self, n_points=100, *, seed=0):
        return self._extend(directions(n_points, 3, seed), 0, np)


class _LargeScale(ContinuousProblem):
    """MaF14/15 use PlatEMO's 20*M variables and two subcomponents per group."""

    def __init__(self, n_var=None, n_obj=3):
        if type(n_obj) is not int or n_obj < 2:
            raise ValueError("Expected at least two objectives")
        if n_var is None:
            n_var = 20 * n_obj
        if type(n_var) is not int or n_var < n_obj:
            raise ValueError("Expected n_var >= n_obj")
        tail = n_var - n_obj + 1
        ratios = []
        c = 0.1
        for _ in range(n_obj):
            c = 3.8 * c * (1 - c)
            ratios.append(c)
        self.sizes = np.floor(np.asarray(ratios) / sum(ratios) * tail / 2).astype(int)
        if min(self.sizes) < 1:
            raise ValueError("Too few variables for the MaF14/15 subcomponents")
        super().__init__(
            n_var, n_obj, np.zeros(n_var), np.r_[np.ones(n_obj - 1), np.full(tail, 10.0)]
        )
        self.problem_name = type(self).__name__
        j = np.arange(n_obj, n_var + 1) / n_var
        self.linkage = 1 + (j if self.kind == 14 else np.cos(j * np.pi / 2))

    def _evaluate(self, x, xp):
        u = x[:, : self.n_obj - 1]
        tail = x[:, self.n_obj - 1 :] * like(x, self.linkage) - 10 * x[:, :1]
        start, groups = 0, []
        for i, size in enumerate(self.sizes):
            z = tail[:, start : start + 2 * size].reshape(len(x), 2, size)
            start += 2 * size
            if self.kind == 14 and i % 2 == 0:
                v = (z**2 + 20 * xp.sin(np.pi * z) ** 2).sum(axis=2)
            elif self.kind == 14:
                a, b = z[:, :, :-1], z[:, :, 1:]
                v = (100 * (a**2 - b) ** 2 + (a - 1) ** 2).sum(axis=2)
            elif i % 2 == 0:
                w = like(x, np.sqrt(np.arange(1, size + 1)))
                v = (z**2).sum(axis=2) / 4000 - xp.cos(z / w).prod(axis=2) + 1
            else:
                v = (z**2).sum(axis=2)
            groups.append(v.mean(axis=1) / int(size))
        g = xp.stack(groups, axis=1)
        if self.kind == 14:
            return (1 + g) * simplex(u, xp)
        following = join(xp, g[:, 1:], xp.zeros_like(g[:, :1]))
        return (1 + g + following) * (1 - spherical(u, xp))

    def get_pf(self, n_points=100, *, seed=0):
        if self.kind == 15:
            return 1 - directions(n_points, self.n_obj, seed)
        check_count(n_points)
        if n_points < self.n_obj:
            raise ValueError("Request at least n_obj points")
        rest = np.random.default_rng(seed).dirichlet(np.ones(self.n_obj), n_points - self.n_obj)
        return np.vstack((np.eye(self.n_obj), rest))


class MAF14(_LargeScale):
    kind = 14


class MAF15(_LargeScale):
    kind = 15
