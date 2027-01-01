"""
ZDT test suite for multi-objective problem
Reference
----------
    Zitzler, E., Deb, K., & Thiele, L. (2000). Comparison of multiobjective
    evolutionary algorithms: Empirical results. Evolutionary computation,
    8(2), 173-195. DOI: 10.1162/106365600568202
"""
import numpy as np
import torch
from matplotlib import pyplot as plt
from libmoon.problem.synthetic.mop import BaseMOP


class _ContinuousZDT(BaseMOP):
    def get_pf(self, n_points=100):
        from ._shapes import check_count
        check_count(n_points)
        return self._get_pf(n_points)


class ZDT1(_ContinuousZDT):
    independent_rows = True
    def __init__(self, n_var=30, n_obj=2):
        lbound = np.zeros(n_var)
        ubound = np.ones(n_var)
        super().__init__(n_var=n_var,
                         n_obj=n_obj,
                         lbound=lbound,
                         ubound=ubound, )
        self.problem_name = 'ZDT1'
        # sqrt(f1/g) has an unbounded derivative at f1=0. Keep the true
        # evaluation box intact, including the Pareto face x[1:]=0.
        self.gradient_lbound = lbound.copy()
        self.gradient_lbound[0] = 1e-5

    def _evaluate_torch(self, x: torch.Tensor):
        f1 = x[:, 0]
        n = x.shape[-1]
        g = 1 + 9/(n-1) * torch.sum(x[:, 1:], dim=1)
        h = 1 - torch.sqrt(f1 / g)
        f2 = g * h
        return torch.stack((f1, f2), dim=1)

    def _evaluate_numpy(self, x: np.ndarray):
        assert len(x.shape)==2
        n = x.shape[-1]
        f1 = x[:, 0]
        g = 1 + 9 / (n-1) * np.sum(x[:, 1:], axis=1)
        f2 = g * (1 - np.sqrt(f1 / g))
        return np.stack((f1, f2), axis=1)

    def _get_pf(self, n_points: int = 100):
        f1 = np.linspace(0, 1, n_points)
        f2 = 1 - np.sqrt(f1)
        return np.stack((f1, f2), axis=1)


class ZDT2(_ContinuousZDT):
    independent_rows = True
    def __init__(self, n_var=30, n_obj=2):
        lbound = np.zeros(n_var)
        ubound = np.ones(n_var)
        super().__init__(n_var=n_var,
                         n_obj=n_obj,
                         lbound=lbound,
                         ubound=ubound)
        self.problem_name = 'ZDT2'

    def _evaluate_torch(self, x: torch.Tensor):
        f1 = x[:, 0]
        g = 1 + 9 * torch.mean(x[:, 1:], dim=1)
        f2 = g * (1 - (f1 / g) ** 2)
        return torch.stack((f1, f2), dim=1)

    def _evaluate_numpy(self, x: np.ndarray):
        f1 = x[:, 0]
        g = 1 + 9 * np.mean(x[:, 1:], axis=1)
        f2 = g * (1 - (f1 / g) ** 2)
        return np.stack((f1, f2), axis=1)

    def _get_pf(self, n_points: int = 100):
        f1 = np.linspace(0, 1, n_points)
        f2 = 1 - f1 ** 2
        return np.stack((f1, f2), axis=1)


class ZDT3(_ContinuousZDT):
    independent_rows = True
    def __init__(self, n_var=30, n_obj=2, lbound=None, ubound=None):
        lbound = np.zeros(n_var) if lbound is None else np.array(lbound, copy=True)
        ubound = np.ones(n_var) if ubound is None else np.array(ubound, copy=True)
        super().__init__(n_var=n_var,
                         n_obj=n_obj,
                         lbound=lbound,
                         ubound=ubound, )
        self.problem_name = 'ZDT3'

    def _evaluate_torch(self, x: torch.Tensor):
        f1 = x[:, 0]
        g = 1 + 9 * torch.mean(x[:, 1:], dim=1)
        f2 = g * (1 - torch.sqrt(f1 / g) - f1 / g * torch.sin(10 * np.pi * f1))
        return torch.stack((f1, f2), dim=1)

    def _evaluate_numpy(self, x: np.ndarray):
        f1 = x[:, 0]
        g = 1 + 9 * np.mean(x[:, 1:], axis=1)
        f2 = g * (1 - np.sqrt(f1 / g) - f1 / g * np.sin(10 * np.pi * f1))
        return np.stack((f1, f2), axis=1)

    def get_pf(self, n_points=100):
        """Sample the five strictly decreasing records of the second objective."""
        from ._shapes import check_count
        check_count(n_points)
        # Each right endpoint solves f2'(t) = 0. The next interval opens
        # just after f2(t) equals the preceding minimum (an excluded tie).
        starts = [0., .1822287280294, .4093136748087, .6183967944393, .8233317983267]
        ends = [.0830015349269116, .2577623633878302, .4538821040888302,
                .6525117038046626, .8518328654364137]
        # Stay inside the open endpoints, even after floating-point rounding.
        start = np.array(starts)
        start[1:] += 1e-12
        if n_points < 5:
            f1 = np.r_[0., ends][np.rint(np.linspace(0, 5, n_points)).astype(int)]
        else:
            q, r = divmod(n_points, 5)
            f1 = np.concatenate([np.linspace(a, b, q + (i < r)) if q + (i < r) > 1
                                 else np.array([a if i == 0 else b])
                                 for i, (a, b) in enumerate(zip(start, ends))])
        return np.column_stack((f1, 1 - np.sqrt(f1) - f1 * np.sin(10 * np.pi * f1)))

    def _get_pf(self, n_points: int = 100):
        # Preserve pymoo's rounded boundaries for historical benchmark replay.
        f1 = np.hstack([np.linspace(0, 0.0830015349, int(n_points / 5)),
                        np.linspace(0.1822287800, 0.2577623634, int(n_points / 5)),
                        np.linspace(0.4093136748, 0.4538821041, int(n_points / 5)),
                        np.linspace(0.6183967944, 0.6525117038, int(n_points / 5)),
                        np.linspace(0.8233317983, 0.8518328654, n_points - 4 * int(n_points / 5))])
        f2 = 1 - np.sqrt(f1) - f1 * np.sin(10 * np.pi * f1)
        return np.stack((f1, f2), axis=1)


class ZDT4(_ContinuousZDT):
    independent_rows = True

    def __init__(self, n_var=10, n_obj=2, lbound=None, ubound=None):
        lbound = -5 * np.ones(n_var) if lbound is None else np.array(lbound, copy=True)
        ubound = 5 * np.ones(n_var) if ubound is None else np.array(ubound, copy=True)
        lbound[0] = 0
        ubound[0] = 1

        super().__init__(n_var=n_var,
                         n_obj=n_obj,
                         lbound=lbound,
                         ubound=ubound, )
        self.problem_name = 'ZDT4'


    def _evaluate_torch(self, x: torch.Tensor):
        f1 = x[:, 0]
        g = 1 + 10 * (self.n_var - 1) + torch.sum(x[:, 1:] ** 2 - 10 * torch.cos(4 * np.pi * x[:, 1:]), dim=1)
        f2 = g * (1 - torch.sqrt(f1 / g))
        return torch.stack((f1, f2), dim=1)

    def _evaluate_numpy(self, x: np.ndarray):
        f1 = x[:, 0]
        g = 1 + 10 * (self.n_var - 1) + np.sum(x[:, 1:] ** 2 - 10 * np.cos(4 * np.pi * x[:, 1:]), axis=1)
        f2 = g * (1 - np.sqrt(f1 / g))
        return np.stack((f1, f2), axis=1)

    def _get_pf(self, n_points: int = 100):
        f1 = np.linspace(0, 1, n_points)
        f2 = 1 - np.sqrt(f1)
        return np.stack((f1, f2), axis=1)


class ZDT5(BaseMOP):
    """Binary deceptive benchmark, with 30 lead bits and five bits per tail block."""

    problem_name = "ZDT5"
    encoding = "binary"

    def __init__(self, n_var=80):
        if type(n_var) is not int or n_var < 35 or (n_var - 30) % 5:
            raise ValueError("ZDT5 requires 30 + 5*k bits, with k >= 1")
        super().__init__(n_var, 2, np.zeros(n_var), np.ones(n_var))
        self.blocks = (n_var - 30) // 5

    def _evaluate(self, x, xp):
        if x.ndim != 2 or x.shape[1] != self.n_var or not ((x == 0) | (x == 1)).all():
            raise ValueError(f"ZDT5 expects {self.n_var} binary entries per row")
        f1 = 1 + x[:, :30].sum(axis=1)
        counts = x[:, 30:].reshape(len(x), self.blocks, 5).sum(axis=2)
        g = xp.where(counts == 5, 1, counts + 2).sum(axis=1)
        return xp.stack((f1, g / f1), axis=1)

    def _evaluate_numpy(self, x):
        return self._evaluate(x, np)

    def _evaluate_torch(self, x):
        if x.requires_grad:
            raise ValueError("ZDT5 is binary and has no continuous gradient")
        return self._evaluate(x, torch)

    def get_pf(self, n_points=31):
        from ._shapes import check_count
        check_count(n_points)
        f = np.rint(np.linspace(1, 31, min(n_points, 31)))
        return np.column_stack((f, self.blocks / f))


class ZDT6(_ContinuousZDT):
    independent_rows = True

    def __init__(self, n_var=30, n_obj=2, lbound=None, ubound=None) -> None:
        lbound = np.zeros(n_var) if lbound is None else np.array(lbound, copy=True)
        ubound = np.ones(n_var) if ubound is None else np.array(ubound, copy=True)
        super().__init__(n_var=n_var,
                         n_obj=n_obj,
                         lbound=lbound,
                         ubound=ubound, )
        self.problem_name = 'ZDT6'


    def _evaluate_torch(self, x: torch.Tensor):
        f1 = 1 - torch.exp(-4 * x[:, 0]) * (torch.sin(6 * np.pi * x[:, 0])) ** 6
        g = 1 + 9 * (torch.sum(x[:, 1:], dim=1) / (self.n_var - 1)) ** 0.25
        f2 = g * (1 - (f1 / g) ** 2)
        return torch.stack((f1, f2), dim=1)

    def _evaluate_numpy(self, x: np.ndarray):
        f1 = 1 - np.exp(-4 * x[:, 0]) * (np.sin(6 * np.pi * x[:, 0])) ** 6
        g = 1 + 9 * (np.sum(x[:, 1:], axis=1) / (self.n_var - 1)) ** 0.25
        f2 = g * (1 - (f1 / g) ** 2)
        return np.stack((f1, f2), axis=1)

    def _get_pf(self, n_points: int = 100):
        # The damped sinusoid first attains its maximum at this stationary point.
        theta = np.arctan(9 * np.pi)
        lo = 1 - np.exp(-2 * theta / (3 * np.pi)) * np.sin(theta)**6
        f1 = np.linspace(lo, 1, n_points)
        f2 = 1 - f1 ** 2
        return np.stack((f1, f2), axis=1)


if __name__ == '__main__':
    problem = ZDT3()

    res = problem.evaluate(torch.rand(10, problem.get_number_variable))
    pf = problem.get_pf()
    x = np.random.rand(10, problem.get_number_variable)
    y = problem.evaluate(x)

    plt.scatter(pf[:, 0], pf[:, 1], c='none', edgecolors='r')
    plt.show()
