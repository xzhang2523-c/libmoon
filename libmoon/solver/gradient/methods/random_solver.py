import torch
from libmoon.solver.gradient.methods.base_solver import GradBaseSolver
from torch import Tensor
import numpy as np
from libmoon.problem.synthetic.zdt import ZDT1
from libmoon.solver.gradient.methods.base_solver import RandomCore

class CoreRandom:
    def __init__(self, args):
        self.args = args

    def get_weight(self):
        return Tensor(np.random.rand(10, 2))

class RandomSolver(GradBaseSolver):
    def __init__(self, step_size=1e-3, n_iter=None, tol=1e-3, problem=None, prefs=None,
                 *, n_epoch=None, folder_name=None):
        if n_iter is not None and n_epoch is not None and n_iter != n_epoch:
            raise ValueError('n_iter and n_epoch must agree when both are provided')
        epochs = n_epoch if n_epoch is not None else (n_iter if n_iter is not None else 500)
        if problem is None or prefs is None:
            raise ValueError('problem and prefs are required')
        self.n_iter = epochs
        self.problem = problem
        self.prefs = prefs
        self.solver_name = 'Random'
        self.solver_cls = RandomCore(problem.n_var, prefs)
        super().__init__(step_size, epochs, tol, self.solver_cls)

    def solve(self, x_init):
        return super().solve(self.problem, x_init, self.prefs)

if __name__ == '__main__':
    problem = ZDT1(n_var=10)
    solver = RandomSolver(0.1, 100, 1e-6)
    x = torch.rand((10,10))
    pref_1d = torch.linspace(0, 1, 10)
    prefs = torch.stack((pref_1d, 1 - pref_1d), dim=1)
    res = solver.solve(problem, x, prefs)
