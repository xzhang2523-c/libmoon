"""Tanabe–Ishibuchi RE suite, batched NumPy and PyTorch implementation.

Adapted from ryojitanabe/reproblems, revision 7876b4e465eac381a256e461d1310b8bb2b92846.
Copyright (c) 2026 Ryoji Tanabe. MIT license in libmoon/third_party/reproblems.
"""

import math
from functools import lru_cache
from operator import pow
from pathlib import Path

import numpy as np
import torch

from ..normalization import ObjectiveScaling
from ..synthetic._shapes import ContinuousProblem, check_count, like


@lru_cache(maxsize=16)
def _reference(name):
    folder = Path(__file__).resolve().parents[2] / "third_party" / "reproblems"
    pf = np.loadtxt(folder / f"{name}.txt")
    pf.setflags(write=False)
    return pf


def _positive(x, xp):
    return xp.where(x > 0, x, 0.0)


def _nearest(x, choices):
    grid = like(x, choices)
    return grid[abs(x[:, None] - grid).argmin(axis=1)]


class REProblem(ObjectiveScaling, ContinuousProblem):
    """Physical decision variables and optional objective normalization.

    The extrema are fixed by the bundled approximate front. No clipping or
    within-batch rescaling is performed. Original inequality violations are
    already represented by the final objective where applicable.
    """

    def __init__(self, *, normalize=True):
        if not isinstance(normalize, bool):
            raise TypeError("normalize must be a boolean")
        lo, hi = self.bounds
        self.problem_name = type(self).__name__
        self.normalize = normalize
        pf = _reference(self.problem_name)
        self.ideal = pf.min(axis=0)
        self.nadir = pf.max(axis=0)
        super().__init__(len(lo), pf.shape[1], np.array(lo, float), np.array(hi, float))

    def _evaluate(self, x, xp):
        f = self._raw(x, xp)
        return self.normalize_objectives(f) if self.normalize else f

    def get_pf(self, n_points=None, *, seed=0):
        """All published rows by default, or a reproducible subset without replacement."""
        y = _reference(self.problem_name)
        if n_points is not None:
            check_count(n_points)
            if n_points < len(y):
                y = y[np.random.default_rng(seed).choice(len(y), n_points, replace=False)]
        return self.normalize_objectives(y) if self.normalize else y.copy()


class RE21(REProblem):
    bounds = [1.0, 1.4142135623730951, 1.4142135623730951, 1.0], [3.0, 3.0, 3.0, 3.0]
    n_original_constraints = 0

    def _raw(self, x, xp):
        x1 = x[:, 0]
        x2 = x[:, 1]
        x3 = x[:, 2]
        x4 = x[:, 3]
        F = 10.0
        E = 2.0 * 1e5
        L = 200.0
        f0 = L * ((2 * x1) + math.sqrt(2.0) * x2 + xp.sqrt(x3) + x4)
        f1 = ((F * L) / E) * (
            (2.0 / x1) + (2.0 * math.sqrt(2.0) / x2) - (2.0 * math.sqrt(2.0) / x3) + (2.0 / x4)
        )
        return xp.stack([f0, f1], axis=1)


class RE22(REProblem):
    bounds = [0.2, 0.0, 0.0], [15.0, 20.0, 40.0]
    n_original_constraints = 2
    feasible_vals = [
        0.2,
        0.31,
        0.4,
        0.44,
        0.6,
        0.62,
        0.79,
        0.8,
        0.88,
        0.93,
        1.0,
        1.2,
        1.24,
        1.32,
        1.4,
        1.55,
        1.58,
        1.6,
        1.76,
        1.8,
        1.86,
        2.0,
        2.17,
        2.2,
        2.37,
        2.4,
        2.48,
        2.6,
        2.64,
        2.79,
        2.8,
        3.0,
        3.08,
        # Preserve the two separate entries in the authors' Python table.
        3.0,
        10.0,
        3.16,
        3.41,
        3.52,
        3.6,
        3.72,
        3.95,
        3.96,
        4.0,
        4.03,
        4.2,
        4.34,
        4.4,
        4.65,
        4.74,
        4.8,
        4.84,
        5.0,
        5.28,
        5.4,
        5.53,
        5.72,
        6.0,
        6.16,
        6.32,
        6.6,
        7.11,
        7.2,
        7.8,
        7.9,
        8.0,
        8.4,
        8.69,
        9.0,
        9.48,
        10.27,
        11.0,
        11.06,
        11.85,
        12.0,
        13.0,
        14.0,
        15.0,
    ]

    def _raw(self, x, xp):
        if (x[:, 1] == 0).any():
            raise ValueError("RE22 is singular for x2=0")
        x1 = _nearest(x[:, 0], self.feasible_vals)
        x2 = x[:, 1]
        x3 = x[:, 2]
        f0 = (29.4 * x1) + (0.6 * x2 * x3)
        c0 = (x1 * x3) - 7.735 * ((x1 * x1) / x2) - 180.0
        c1 = 4.0 - (x3 / x2)
        f1 = _positive(-xp.stack([c0, c1], axis=1), xp).sum(axis=1)
        return xp.stack([f0, f1], axis=1)


class RE23(REProblem):
    bounds = [1.0, 1.0, 10.0, 10.0], [100.0, 100.0, 200.0, 240.0]
    n_original_constraints = 3

    def _raw(self, x, xp):
        x1 = 0.0625 * xp.round(x[:, 0])
        x2 = 0.0625 * xp.round(x[:, 1])
        x3 = x[:, 2]
        x4 = x[:, 3]
        f0 = (
            (0.6224 * x1 * x3 * x4)
            + (1.7781 * x2 * x3 * x3)
            + (3.1661 * x1 * x1 * x4)
            + (19.84 * x1 * x1 * x3)
        )
        c0 = x1 - (0.0193 * x3)
        c1 = x2 - (0.00954 * x3)
        c2 = (math.pi * x3 * x3 * x4) + ((4.0 / 3.0) * (math.pi * x3 * x3 * x3)) - 1296000
        f1 = _positive(-xp.stack([c0, c1, c2], axis=1), xp).sum(axis=1)
        return xp.stack([f0, f1], axis=1)


class RE24(REProblem):
    bounds = [0.5, 0.5], [4.0, 50.0]
    n_original_constraints = 4

    def _raw(self, x, xp):
        x1 = x[:, 0]
        x2 = x[:, 1]
        f0 = x1 + (120 * x2)
        E = 700000
        sigma_b_max = 700
        tau_max = 450
        delta_max = 1.5
        sigma_k = (E * x1 * x1) / 100
        sigma_b = 4500 / (x1 * x2)
        tau = 1800 / x2
        delta = (56.2 * 10000) / (E * x1 * x2 * x2)
        c0 = 1 - (sigma_b / sigma_b_max)
        c1 = 1 - (tau / tau_max)
        c2 = 1 - (delta / delta_max)
        c3 = 1 - (sigma_b / sigma_k)
        f1 = _positive(-xp.stack([c0, c1, c2, c3], axis=1), xp).sum(axis=1)
        return xp.stack([f0, f1], axis=1)


class RE25(REProblem):
    bounds = [1.0, 0.6, 0.09], [70.0, 3.0, 0.5]
    n_original_constraints = 6
    feasible_vals = [
        0.009,
        0.0095,
        0.0104,
        0.0118,
        0.0128,
        0.0132,
        0.014,
        0.015,
        0.0162,
        0.0173,
        0.018,
        0.02,
        0.023,
        0.025,
        0.028,
        0.032,
        0.035,
        0.041,
        0.047,
        0.054,
        0.063,
        0.072,
        0.08,
        0.092,
        0.105,
        0.12,
        0.135,
        0.148,
        0.162,
        0.177,
        0.192,
        0.207,
        0.225,
        0.244,
        0.263,
        0.283,
        0.307,
        0.331,
        0.362,
        0.394,
        0.4375,
        0.5,
    ]

    def _raw(self, x, xp):
        x1 = xp.round(x[:, 0])
        x2 = x[:, 1]
        x3 = _nearest(x[:, 2], self.feasible_vals)
        f0 = (math.pi * math.pi * x2 * x3 * x3 * (x1 + 2)) / 4.0
        Cf = ((4.0 * (x2 / x3) - 1) / (4.0 * (x2 / x3) - 4)) + (0.615 * x3 / x2)
        Fmax = 1000.0
        S = 189000.0
        G = 11.5 * 1e6
        K = (G * x3 * x3 * x3 * x3) / (8 * x1 * x2 * x2 * x2)
        lmax = 14.0
        lf = (Fmax / K) + 1.05 * (x1 + 2) * x3
        Fp = 300.0
        sigmaP = Fp / K
        sigmaPM = 6
        sigmaW = 1.25
        c0 = -((8 * Cf * Fmax * x2) / (math.pi * x3 * x3 * x3)) + S
        c1 = -lf + lmax
        c2 = -3 + (x2 / x3)
        c3 = -sigmaP + sigmaPM
        c4 = -sigmaP - ((Fmax - Fp) / K) - 1.05 * (x1 + 2) * x3 + lf
        c5 = sigmaW - ((Fmax - Fp) / K)
        f1 = _positive(-xp.stack([c0, c1, c2, c3, c4, c5], axis=1), xp).sum(axis=1)
        return xp.stack([f0, f1], axis=1)


class RE31(REProblem):
    bounds = [1e-05, 1e-05, 1.0], [100.0, 100.0, 3.0]
    n_original_constraints = 3

    def _raw(self, x, xp):
        x1 = x[:, 0]
        x2 = x[:, 1]
        x3 = x[:, 2]
        f0 = x1 * xp.sqrt(16.0 + (x3 * x3)) + x2 * xp.sqrt(1.0 + x3 * x3)
        f1 = (20.0 * xp.sqrt(16.0 + (x3 * x3))) / (x1 * x3)
        c0 = 0.1 - f0
        c1 = 100000.0 - f1
        c2 = 100000 - ((80.0 * xp.sqrt(1.0 + x3 * x3)) / (x3 * x2))
        f2 = _positive(-xp.stack([c0, c1, c2], axis=1), xp).sum(axis=1)
        return xp.stack([f0, f1, f2], axis=1)


class RE32(REProblem):
    bounds = [0.125, 0.1, 0.1, 0.125], [5.0, 10.0, 10.0, 5.0]
    n_original_constraints = 4

    def _raw(self, x, xp):
        x1 = x[:, 0]
        x2 = x[:, 1]
        x3 = x[:, 2]
        x4 = x[:, 3]
        P = 6000
        L = 14
        E = 30 * 1e6
        G = 12 * 1e6
        tauMax = 13600
        sigmaMax = 30000
        f0 = (1.10471 * x1 * x1 * x2) + (0.04811 * x3 * x4) * (14.0 + x2)
        f1 = (4 * P * L * L * L) / (E * x4 * x3 * x3 * x3)
        M = P * (L + (x2 / 2))
        tmpVar = ((x2 * x2) / 4.0) + pow((x1 + x3) / 2.0, 2)
        R = xp.sqrt(tmpVar)
        tmpVar = ((x2 * x2) / 12.0) + pow((x1 + x3) / 2.0, 2)
        J = 2 * math.sqrt(2) * x1 * x2 * tmpVar
        tauDashDash = (M * R) / J
        tauDash = P / (math.sqrt(2) * x1 * x2)
        tmpVar = (
            tauDash * tauDash
            + ((2 * tauDash * tauDashDash * x2) / (2 * R))
            + (tauDashDash * tauDashDash)
        )
        tau = xp.sqrt(tmpVar)
        sigma = (6 * P * L) / (x4 * x3 * x3)
        tmpVar = 4.013 * E * xp.sqrt((x3 * x3 * x4 * x4 * x4 * x4 * x4 * x4) / 36.0) / (L * L)
        tmpVar2 = (x3 / (2 * L)) * math.sqrt(E / (4 * G))
        PC = tmpVar * (1 - tmpVar2)
        c0 = tauMax - tau
        c1 = sigmaMax - sigma
        c2 = x4 - x1
        c3 = PC - P
        f2 = _positive(-xp.stack([c0, c1, c2, c3], axis=1), xp).sum(axis=1)
        return xp.stack([f0, f1, f2], axis=1)


class RE33(REProblem):
    bounds = [55.0, 75.0, 1000.0, 11.0], [80.0, 110.0, 3000.0, 20.0]
    n_original_constraints = 4

    def _raw(self, x, xp):
        if (x[:, 0] == x[:, 1]).any():
            raise ValueError("RE33 is singular for equal radii")
        x1 = x[:, 0]
        x2 = x[:, 1]
        x3 = x[:, 2]
        x4 = x[:, 3]
        f0 = 4.9 * 1e-5 * (x2 * x2 - x1 * x1) * (x4 - 1.0)
        f1 = ((9.82 * 1e6) * (x2 * x2 - x1 * x1)) / (x3 * x4 * (x2 * x2 * x2 - x1 * x1 * x1))
        c0 = (x2 - x1) - 20.0
        c1 = 0.4 - (x3 / (3.14 * (x2 * x2 - x1 * x1)))
        c2 = 1.0 - (2.22 * 1e-3 * x3 * (x2 * x2 * x2 - x1 * x1 * x1)) / pow((x2 * x2 - x1 * x1), 2)
        c3 = (2.66 * 1e-2 * x3 * x4 * (x2 * x2 * x2 - x1 * x1 * x1)) / (x2 * x2 - x1 * x1) - 900.0
        f2 = _positive(-xp.stack([c0, c1, c2, c3], axis=1), xp).sum(axis=1)
        return xp.stack([f0, f1, f2], axis=1)


class RE34(REProblem):
    bounds = [1, 1, 1, 1, 1], [3, 3, 3, 3, 3]
    n_original_constraints = 0

    def _raw(self, x, xp):
        x1 = x[:, 0]
        x2 = x[:, 1]
        x3 = x[:, 2]
        x4 = x[:, 3]
        x5 = x[:, 4]
        f0 = (
            1640.2823
            + (2.3573285 * x1)
            + (2.3220035 * x2)
            + (4.5688768 * x3)
            + (7.7213633 * x4)
            + (4.4559504 * x5)
        )
        f1 = (
            6.5856
            + (1.15 * x1)
            - (1.0427 * x2)
            + (0.9738 * x3)
            + (0.8364 * x4)
            - (0.3695 * x1 * x4)
            + (0.0861 * x1 * x5)
            + (0.3628 * x2 * x4)
            - (0.1106 * x1 * x1)
            - (0.3437 * x3 * x3)
            + (0.1764 * x4 * x4)
        )
        f2 = (
            -0.0551
            + (0.0181 * x1)
            + (0.1024 * x2)
            + (0.0421 * x3)
            - (0.0073 * x1 * x2)
            + (0.024 * x2 * x3)
            - (0.0118 * x2 * x4)
            - (0.0204 * x3 * x4)
            - (0.008 * x3 * x5)
            - (0.0241 * x2 * x2)
            + (0.0109 * x4 * x4)
        )
        return xp.stack([f0, f1, f2], axis=1)


class RE35(REProblem):
    bounds = [2.6, 0.7, 17.0, 7.3, 7.3, 2.9, 5.0], [3.6, 0.8, 28.0, 8.3, 8.3, 3.9, 5.5]
    n_original_constraints = 11

    def _raw(self, x, xp):
        x1 = x[:, 0]
        x2 = x[:, 1]
        x3 = xp.round(x[:, 2])
        x4 = x[:, 3]
        x5 = x[:, 4]
        x6 = x[:, 5]
        x7 = x[:, 6]
        f0 = (
            0.7854 * x1 * (x2 * x2) * (((10.0 * x3 * x3) / 3.0) + (14.933 * x3) - 43.0934)
            - 1.508 * x1 * (x6 * x6 + x7 * x7)
            + 7.477 * (x6 * x6 * x6 + x7 * x7 * x7)
            + 0.7854 * (x4 * x6 * x6 + x5 * x7 * x7)
        )
        tmpVar = pow((745.0 * x4) / (x2 * x3), 2.0) + 1.69 * 1e7
        f1 = xp.sqrt(tmpVar) / (0.1 * x6 * x6 * x6)
        c0 = -(1.0 / (x1 * x2 * x2 * x3)) + 1.0 / 27.0
        c1 = -(1.0 / (x1 * x2 * x2 * x3 * x3)) + 1.0 / 397.5
        c2 = -(x4 * x4 * x4) / (x2 * x3 * x6 * x6 * x6 * x6) + 1.0 / 1.93
        c3 = -(x5 * x5 * x5) / (x2 * x3 * x7 * x7 * x7 * x7) + 1.0 / 1.93
        c4 = -(x2 * x3) + 40.0
        c5 = -(x1 / x2) + 12.0
        c6 = -5.0 + (x1 / x2)
        c7 = -1.9 + x4 - 1.5 * x6
        c8 = -1.9 + x5 - 1.1 * x7
        c9 = -f1 + 1300.0
        tmpVar = pow((745.0 * x5) / (x2 * x3), 2.0) + 1.575 * 1e8
        c10 = -xp.sqrt(tmpVar) / (0.1 * x7 * x7 * x7) + 1100.0
        f2 = _positive(-xp.stack([c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10], axis=1), xp).sum(
            axis=1
        )
        return xp.stack([f0, f1, f2], axis=1)


class RE36(REProblem):
    bounds = [12, 12, 12, 12], [60, 60, 60, 60]
    n_original_constraints = 1

    def _raw(self, x, xp):
        x1 = xp.round(x[:, 0])
        x2 = xp.round(x[:, 1])
        x3 = xp.round(x[:, 2])
        x4 = xp.round(x[:, 3])
        f0 = xp.abs(6.931 - ((x3 / x1) * (x4 / x2)))
        f1 = xp.amax(xp.round(x), axis=1)
        c0 = 0.5 - (f0 / 6.931)
        f2 = _positive(-xp.stack([c0], axis=1), xp).sum(axis=1)
        return xp.stack([f0, f1, f2], axis=1)


class RE37(REProblem):
    bounds = [0, 0, 0, 0], [1, 1, 1, 1]
    n_original_constraints = 0

    def _raw(self, x, xp):
        xAlpha = x[:, 0]
        xHA = x[:, 1]
        xOA = x[:, 2]
        xOPTT = x[:, 3]
        f0 = (
            0.692
            + (0.477 * xAlpha)
            - (0.687 * xHA)
            - (0.080 * xOA)
            - (0.0650 * xOPTT)
            - (0.167 * xAlpha * xAlpha)
            - (0.0129 * xHA * xAlpha)
            + (0.0796 * xHA * xHA)
            - (0.0634 * xOA * xAlpha)
            - (0.0257 * xOA * xHA)
            + (0.0877 * xOA * xOA)
            - (0.0521 * xOPTT * xAlpha)
            + (0.00156 * xOPTT * xHA)
            + (0.00198 * xOPTT * xOA)
            + (0.0184 * xOPTT * xOPTT)
        )
        f1 = (
            0.153
            - (0.322 * xAlpha)
            + (0.396 * xHA)
            + (0.424 * xOA)
            + (0.0226 * xOPTT)
            + (0.175 * xAlpha * xAlpha)
            + (0.0185 * xHA * xAlpha)
            - (0.0701 * xHA * xHA)
            - (0.251 * xOA * xAlpha)
            + (0.179 * xOA * xHA)
            + (0.0150 * xOA * xOA)
            + (0.0134 * xOPTT * xAlpha)
            + (0.0296 * xOPTT * xHA)
            + (0.0752 * xOPTT * xOA)
            + (0.0192 * xOPTT * xOPTT)
        )
        f2 = (
            0.370
            - (0.205 * xAlpha)
            + (0.0307 * xHA)
            + (0.108 * xOA)
            + (1.019 * xOPTT)
            - (0.135 * xAlpha * xAlpha)
            + (0.0141 * xHA * xAlpha)
            + (0.0998 * xHA * xHA)
            + (0.208 * xOA * xAlpha)
            - (0.0301 * xOA * xHA)
            - (0.226 * xOA * xOA)
            + (0.353 * xOPTT * xAlpha)
            - (0.0497 * xOPTT * xOA)
            - (0.423 * xOPTT * xOPTT)
            + (0.202 * xHA * xAlpha * xAlpha)
            - (0.281 * xOA * xAlpha * xAlpha)
            - (0.342 * xHA * xHA * xAlpha)
            - (0.245 * xHA * xHA * xOA)
            + (0.281 * xOA * xOA * xHA)
            - (0.184 * xOPTT * xOPTT * xAlpha)
            - (0.281 * xHA * xAlpha * xOA)
        )
        return xp.stack([f0, f1, f2], axis=1)


class RE41(REProblem):
    bounds = [0.5, 0.45, 0.5, 0.5, 0.875, 0.4, 0.4], [1.5, 1.35, 1.5, 1.5, 2.625, 1.2, 1.2]
    n_original_constraints = 10

    def _raw(self, x, xp):
        x1 = x[:, 0]
        x2 = x[:, 1]
        x3 = x[:, 2]
        x4 = x[:, 3]
        x5 = x[:, 4]
        x6 = x[:, 5]
        x7 = x[:, 6]
        f0 = (
            1.98
            + 4.9 * x1
            + 6.67 * x2
            + 6.98 * x3
            + 4.01 * x4
            + 1.78 * x5
            + 0.00001 * x6
            + 2.73 * x7
        )
        f1 = 4.72 - 0.5 * x4 - 0.19 * x2 * x3
        Vmbp = 10.58 - 0.674 * x1 * x2 - 0.67275 * x2
        Vfd = 16.45 - 0.489 * x3 * x7 - 0.843 * x5 * x6
        f2 = 0.5 * (Vmbp + Vfd)
        c0 = 1 - (1.16 - 0.3717 * x2 * x4 - 0.0092928 * x3)
        c1 = 0.32 - (
            0.261
            - 0.0159 * x1 * x2
            - 0.06486 * x1
            - 0.019 * x2 * x7
            + 0.0144 * x3 * x5
            + 0.0154464 * x6
        )
        c2 = 0.32 - (
            0.214
            + 0.00817 * x5
            - 0.045195 * x1
            - 0.0135168 * x1
            + 0.03099 * x2 * x6
            - 0.018 * x2 * x7
            + 0.007176 * x3
            + 0.023232 * x3
            - 0.00364 * x5 * x6
            - 0.018 * x2 * x2
        )
        c3 = 0.32 - (0.74 - 0.61 * x2 - 0.031296 * x3 - 0.031872 * x7 + 0.227 * x2 * x2)
        c4 = 32 - (28.98 + 3.818 * x3 - 4.2 * x1 * x2 + 1.27296 * x6 - 2.68065 * x7)
        c5 = 32 - (33.86 + 2.95 * x3 - 5.057 * x1 * x2 - 3.795 * x2 - 3.4431 * x7 + 1.45728)
        c6 = 32 - (46.36 - 9.9 * x2 - 4.4505 * x1)
        c7 = 4 - f1
        c8 = 9.9 - Vmbp
        c9 = 15.7 - Vfd
        f3 = _positive(-xp.stack([c0, c1, c2, c3, c4, c5, c6, c7, c8, c9], axis=1), xp).sum(axis=1)
        return xp.stack([f0, f1, f2, f3], axis=1)


class RE42(REProblem):
    bounds = [150.0, 20.0, 13.0, 10.0, 14.0, 0.63], [274.32, 32.31, 25.0, 11.71, 18.0, 0.75]
    n_original_constraints = 9

    def _raw(self, x, xp):
        x_L = x[:, 0]
        x_B = x[:, 1]
        x_D = x[:, 2]
        x_T = x[:, 3]
        x_Vk = x[:, 4]
        x_CB = x[:, 5]
        displacement = 1.025 * x_L * x_B * x_T * x_CB
        V = 0.5144 * x_Vk
        g = 9.8065
        Fn = V / pow(g * x_L, 0.5)
        a = (4977.06 * x_CB * x_CB) - (8105.61 * x_CB) + 4456.51
        b = (-10847.2 * x_CB * x_CB) + (12817.0 * x_CB) - 6960.32
        power = (pow(displacement, 2.0 / 3.0) * pow(x_Vk, 3.0)) / (a + (b * Fn))
        outfit_weight = 1.0 * pow(x_L, 0.8) * pow(x_B, 0.6) * pow(x_D, 0.3) * pow(x_CB, 0.1)
        steel_weight = 0.034 * pow(x_L, 1.7) * pow(x_B, 0.7) * pow(x_D, 0.4) * pow(x_CB, 0.5)
        machinery_weight = 0.17 * pow(power, 0.9)
        light_ship_weight = steel_weight + outfit_weight + machinery_weight
        ship_cost = 1.3 * (
            (2000.0 * pow(steel_weight, 0.85))
            + (3500.0 * outfit_weight)
            + (2400.0 * pow(power, 0.8))
        )
        capital_costs = 0.2 * ship_cost
        DWT = displacement - light_ship_weight
        running_costs = 40000.0 * pow(DWT, 0.3)
        round_trip_miles = 5000.0
        sea_days = (round_trip_miles / 24.0) * x_Vk
        handling_rate = 8000.0
        daily_consumption = ((0.19 * power * 24.0) / 1000.0) + 0.2
        fuel_price = 100.0
        fuel_cost = 1.05 * daily_consumption * sea_days * fuel_price
        port_cost = 6.3 * pow(DWT, 0.8)
        fuel_carried = daily_consumption * (sea_days + 5.0)
        miscellaneous_DWT = 2.0 * pow(DWT, 0.5)
        cargo_DWT = DWT - fuel_carried - miscellaneous_DWT
        port_days = 2.0 * ((cargo_DWT / handling_rate) + 0.5)
        RTPA = 350.0 / (sea_days + port_days)
        voyage_costs = (fuel_cost + port_cost) * RTPA
        annual_costs = capital_costs + running_costs + voyage_costs
        annual_cargo = cargo_DWT * RTPA
        f0 = annual_costs / annual_cargo
        f1 = light_ship_weight
        f2 = -annual_cargo
        c0 = (x_L / x_B) - 6.0
        c1 = -(x_L / x_D) + 15.0
        c2 = -(x_L / x_T) + 19.0
        c3 = 0.45 * pow(DWT, 0.31) - x_T
        c4 = 0.7 * x_D + 0.7 - x_T
        c5 = 500000.0 - DWT
        c6 = DWT - 3000.0
        c7 = 0.32 - Fn
        KB = 0.53 * x_T
        BMT = ((0.085 * x_CB - 0.002) * x_B * x_B) / (x_T * x_CB)
        KG = 1.0 + 0.52 * x_D
        c8 = (KB + BMT - KG) - (0.07 * x_B)
        f3 = _positive(-xp.stack([c0, c1, c2, c3, c4, c5, c6, c7, c8], axis=1), xp).sum(axis=1)
        return xp.stack([f0, f1, f2, f3], axis=1)


class RE61(REProblem):
    bounds = [0.01, 0.01, 0.01], [0.45, 0.1, 0.1]
    n_original_constraints = 7

    def _raw(self, x, xp):
        f0 = 106780.37 * (x[:, 1] + x[:, 2]) + 61704.67
        f1 = 3000 * x[:, 0]
        f2 = 305700 * 2289 * x[:, 1] / pow(0.06 * 2289, 0.65)
        f3 = 250 * 2289 * xp.exp(-39.75 * x[:, 1] + 9.9 * x[:, 2] + 2.74)
        f4 = 25 * (1.39 / (x[:, 0] * x[:, 1]) + 4940 * x[:, 2] - 80)
        c0 = 1 - (0.00139 / (x[:, 0] * x[:, 1]) + 4.94 * x[:, 2] - 0.08)
        c1 = 1 - (0.000306 / (x[:, 0] * x[:, 1]) + 1.082 * x[:, 2] - 0.0986)
        c2 = 50000 - (12.307 / (x[:, 0] * x[:, 1]) + 49408.24 * x[:, 2] + 4051.02)
        c3 = 16000 - (2.098 / (x[:, 0] * x[:, 1]) + 8046.33 * x[:, 2] - 696.71)
        c4 = 10000 - (2.138 / (x[:, 0] * x[:, 1]) + 7883.39 * x[:, 2] - 705.04)
        c5 = 2000 - (0.417 * x[:, 0] * x[:, 1] + 1721.26 * x[:, 2] - 136.54)
        c6 = 550 - (0.164 / (x[:, 0] * x[:, 1]) + 631.13 * x[:, 2] - 54.48)
        f5 = _positive(-xp.stack([c0, c1, c2, c3, c4, c5, c6], axis=1), xp).sum(axis=1)
        return xp.stack([f0, f1, f2, f3, f4, f5], axis=1)


class RE91(REProblem):
    bounds = [0.5, 0.45, 0.5, 0.5, 0.875, 0.4, 0.4], [1.5, 1.35, 1.5, 1.5, 2.625, 1.2, 1.2]
    n_original_constraints = 0

    def __init__(self, *, normalize=True, seed=0):
        """A fixed seed replays the same noise per batch. None draws fresh noise."""
        super().__init__(normalize=normalize)
        self.seed = seed

    def _raw(self, x, xp):
        noise = like(x, np.random.RandomState(self.seed).standard_normal((len(x), 4)))
        x1 = x[:, 0]
        x2 = x[:, 1]
        x3 = x[:, 2]
        x4 = x[:, 3]
        x5 = x[:, 4]
        x6 = x[:, 5]
        x7 = x[:, 6]
        x8 = 0.006 * (noise[:, 0]) + 0.345
        x9 = 0.006 * (noise[:, 1]) + 0.192
        x10 = 10 * (noise[:, 2]) + 0.0
        x11 = 10 * (noise[:, 3]) + 0.0
        f0 = (
            1.98
            + 4.9 * x1
            + 6.67 * x2
            + 6.98 * x3
            + 4.01 * x4
            + 1.75 * x5
            + 0.00001 * x6
            + 2.73 * x7
        )
        f1 = _positive(
            (1.16 - 0.3717 * x2 * x4 - 0.00931 * x2 * x10 - 0.484 * x3 * x9 + 0.01343 * x6 * x10)
            / 1.0,
            xp,
        )
        f2 = _positive(
            (
                0.261
                - 0.0159 * x1 * x2
                - 0.188 * x1 * x8
                - 0.019 * x2 * x7
                + 0.0144 * x3 * x5
                + 0.87570001 * x5 * x10
                + 0.08045 * x6 * x9
                + 0.00139 * x8 * x11
                + 0.00001575 * x10 * x11
            )
            / 0.32,
            xp,
        )
        f3 = _positive(
            (
                0.214
                + 0.00817 * x5
                - 0.131 * x1 * x8
                - 0.0704 * x1 * x9
                + 0.03099 * x2 * x6
                - 0.018 * x2 * x7
                + 0.0208 * x3 * x8
                + 0.121 * x3 * x9
                - 0.00364 * x5 * x6
                + 0.0007715 * x5 * x10
                - 0.0005354 * x6 * x10
                + 0.00121 * x8 * x11
                + 0.00184 * x9 * x10
                - 0.018 * x2 * x2
            )
            / 0.32,
            xp,
        )
        f4 = _positive(
            (
                0.74
                - 0.61 * x2
                - 0.163 * x3 * x8
                + 0.001232 * x3 * x10
                - 0.166 * x7 * x9
                + 0.227 * x2 * x2
            )
            / 0.32,
            xp,
        )
        tmp = (
            (
                28.98
                + 3.818 * x3
                - 4.2 * x1 * x2
                + 0.0207 * x5 * x10
                + 6.63 * x6 * x9
                - 7.77 * x7 * x8
                + 0.32 * x9 * x10
            )
            + (
                33.86
                + 2.95 * x3
                + 0.1792 * x10
                - 5.057 * x1 * x2
                - 11 * x2 * x8
                - 0.0215 * x5 * x10
                - 9.98 * x7 * x8
                + 22 * x8 * x9
            )
            + (46.36 - 9.9 * x2 - 12.9 * x1 * x8 + 0.1107 * x3 * x10)
        ) / 3
        f5 = _positive(tmp / 32, xp)
        f6 = _positive(
            (
                4.72
                - 0.5 * x4
                - 0.19 * x2 * x3
                - 0.0122 * x4 * x10
                + 0.009325 * x6 * x10
                + 0.000191 * x11 * x11
            )
            / 4.0,
            xp,
        )
        f7 = _positive(
            (
                10.58
                - 0.674 * x1 * x2
                - 1.95 * x2 * x8
                + 0.02054 * x3 * x10
                - 0.0198 * x4 * x10
                + 0.028 * x6 * x10
            )
            / 9.9,
            xp,
        )
        f8 = _positive(
            (
                16.45
                - 0.489 * x3 * x7
                - 0.843 * x5 * x6
                + 0.0432 * x9 * x10
                - 0.0556 * x9 * x11
                - 0.000786 * x11 * x11
            )
            / 15.7,
            xp,
        )
        return xp.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8], axis=1)


RE_PROBLEMS = {
    cls.__name__: cls
    for cls in (
        RE21,
        RE22,
        RE23,
        RE24,
        RE25,
        RE31,
        RE32,
        RE33,
        RE34,
        RE35,
        RE36,
        RE37,
        RE41,
        RE42,
        RE61,
        RE91,
    )
}
