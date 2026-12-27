"""Shape functions shared by the analytical test suites."""

import math

import numpy as np
import torch

from .mop import BaseMOP


def like(x, values):
    if isinstance(x, torch.Tensor):
        return torch.as_tensor(values, dtype=x.dtype, device=x.device)
    return np.asarray(values, dtype=x.dtype)


def join(xp, *cols):
    return xp.concatenate(cols, axis=1) if xp is np else torch.cat(cols, dim=1)


def products(a, b, xp):
    """Prefix products with the complementary factor in reverse objective order."""
    prefix = xp.ones_like(a[:, 0])
    out = []
    for i in range(a.shape[1]):
        out.append(prefix * b[:, i])
        prefix = prefix * a[:, i]
    return xp.stack([prefix, *reversed(out)], axis=1)


def spherical(u, xp):
    return products(xp.sin((1 - u) * (math.pi / 2)), xp.sin(u * (math.pi / 2)), xp)


def simplex(u, xp):
    return products(u, 1 - u, xp)


def check_count(n):
    if type(n) is not int or n < 1:
        raise ValueError("n_points must be a positive integer")


def directions(n, m, seed=0):
    check_count(n)
    if n < m:
        raise ValueError("Request at least n_obj reference points")
    z = np.abs(np.random.default_rng(seed).standard_normal((n - m, m)))
    return np.vstack((np.eye(m), z / np.linalg.norm(z, axis=1, keepdims=True)))


def degenerate_angles(u, g, xp):
    return join(xp, u[:, :1], (0.5 + g * u[:, 1:]) / (1 + g))


def disconnected(u, g, xp):
    h = (u * (1 + xp.sin(3 * math.pi * u))).sum(axis=1)
    return join(xp, u, ((1 + g) * (u.shape[1] + 1) - h)[:, None])


def dtlz_front(kind, n, m, seed):
    check_count(n)
    if kind in (5, 6):
        u = np.full((n, m - 1), 0.5)
        u[:, 0] = np.linspace(0, 1, n)
        return spherical(u, np)
    # DTLZ7: the two increasing records of t*(1+sin(3*pi*t)).
    a, b, c = 0.251411836088917, 0.631626530700061, 0.859400856644724
    u = np.random.default_rng(seed).random((n, m - 1)) * (a + c - b)
    u = np.where(u <= a, u, u + b - a)
    u[0] = 0
    if n > 1:
        u[1] = c
    return disconnected(u, 1.0, np)


class ContinuousProblem(BaseMOP):
    def _check(self, x):
        if x.ndim != 2 or x.shape[1] != self.n_var:
            raise ValueError(f"Expected a matrix with {self.n_var} columns")

    def _evaluate_numpy(self, x):
        self._check(x)
        return self._evaluate(x if x.dtype.kind == "f" else x.astype(float), np)

    def _evaluate_torch(self, x):
        self._check(x)
        return self._evaluate(x if x.is_floating_point() else x.float(), torch)
