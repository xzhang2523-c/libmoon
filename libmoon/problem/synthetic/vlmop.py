import matplotlib.pyplot as plt
import torch
import numpy as np
from libmoon.problem.synthetic.mop import BaseMOP
from ._shapes import check_count


def _quadratic_front(n):
    check_count(n)
    t = np.linspace(0., 1., n)
    return np.column_stack(((1 - t)**2, t**2))


class VLMOP1(BaseMOP):
    independent_rows = True
    def __init__(self, n_var=10, n_obj=2, lbound=None, ubound=None):
        lbound = -np.ones(n_var) if lbound is None else np.array(lbound, copy=True)
        ubound = np.ones(n_var) if ubound is None else np.array(ubound, copy=True)
        super().__init__(n_var=n_var,
                         n_obj=n_obj,
                         lbound=lbound,
                         ubound=ubound, )
        self.problem_name = 'VLMOP1'

    def _evaluate_torch(self, x):
        f1 = torch.norm(x - 1 / np.sqrt(self.n_var), dim=1)**2 / 4
        f2 = torch.norm(x + 1 / np.sqrt(self.n_var), dim=1)**2 / 4
        return torch.stack((f1, f2), dim=1)

    def _evaluate_numpy(self, x):
        f1 = np.linalg.norm(x - 1 / np.sqrt(self.n_var), axis=1)**2 / 4
        f2 = np.linalg.norm(x + 1 / np.sqrt(self.n_var), axis=1)**2 / 4
        return np.stack((f1, f2), axis=1)

    def get_pf(self, n_pareto_points=2000, *, n_points=None):
        return _quadratic_front(n_pareto_points if n_points is None else n_points)


class VLMOP2(BaseMOP):
    independent_rows = True
    def __init__(self, n_var=10, n_obj=2, lbound=None, ubound=None):
        lbound = -np.ones(n_var) if lbound is None else np.array(lbound, copy=True)
        ubound = np.ones(n_var) if ubound is None else np.array(ubound, copy=True)
        super().__init__(n_var=n_var,
                         n_obj=n_obj,
                         lbound=lbound,
                         ubound=ubound, )
        self.problem_name = 'VLMOP2'

    def _evaluate_torch(self, x):
        f1 = 1 - torch.exp(-1 * torch.sum((x - 1 / np.sqrt(self.n_var))**2, dim=1))
        f2 = 1 - torch.exp(-1 * torch.sum((x + 1 / np.sqrt(self.n_var))**2, dim=1))
        return torch.stack((f1, f2), dim=1)

    def _evaluate_numpy(self, x):
        f1 = 1 - np.exp(-1 * np.sum((x - 1 / np.sqrt(self.n_var)) ** 2, axis=1 ) )
        f2 = 1 - np.exp(-1 * np.sum((x + 1 / np.sqrt(self.n_var)) ** 2, axis=1 ) )
        return np.stack((f1, f2), axis=1)


    def get_pf(self, n_pareto_points=2000, *, n_points=None):
        squared = _quadratic_front(n_pareto_points if n_points is None else n_points)
        return -np.expm1(-4 * squared)


if __name__ == '__main__':
    problem = VLMOP2()
    pf = problem.get_pf()
    plt.plot(pf[:, 0], pf[:, 1], '-')
    plt.show()
    print()
