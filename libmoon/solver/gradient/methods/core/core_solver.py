from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda, solve_mgda_batch
import torch

import numpy as np
from libmoon.solver.gradient.methods.base_solver import GradBaseSolver
from torch.autograd import Variable
from tqdm import tqdm
import torch
from torch.optim import SGD
from numpy import array
from pymoo.indicators.hv import HV
from libmoon.util.constant import solution_eps, get_hv_ref
from libmoon.util.gradient import get_moo_Jacobian
from libmoon.problem.synthetic.zdt import ZDT1

from libmoon.solver.gradient.methods.gradhv_solver import HVMaxSolver
from libmoon.solver.gradient.methods.pmtl_solver import get_d_paretomtl_init, get_d_paretomtl
from libmoon.solver.gradient.methods.epo_solver import EPO_LP, mu, adjustments
from libmoon.solver.gradient.methods.epo_solver import solve_epo as _solve_epo


def solve_epo(Jacobian, losses, pref, epo_lp):
    """Historical core path returns weights only."""
    return _solve_epo(Jacobian, losses, pref, epo_lp)[1]


'''
    MGDASolver.
'''
class MGDAUBCore():
    def __init__(self):
        self.core_name = 'MGDAUBCore'

    def get_alpha_batch(self, jacobian, losses):
        # Preserve per-row extension hooks on custom and instrumented cores.
        if getattr(self.get_alpha, "__func__", None) is self._default_alpha.__func__:
            return solve_mgda_batch(jacobian)
        return torch.stack([self.get_alpha(j, f, i)
                            for i, (j, f) in enumerate(zip(jacobian, losses))])

    def get_alpha(self, Jacobian, losses, idx):
        alpha = solve_mgda(Jacobian)
        return alpha

    _default_alpha = get_alpha


from libmoon.solver.gradient.methods.base_solver import RandomCore









if __name__ == '__main__':
    from libmoon.solver.gradient.methods.epo_solver import EPOCore
    #
    n_prob = 5
    n_obj = 2
    n_var = 10
    problem = ZDT1(n_var)
    pref_1d = np.linspace(1e-3, 1-1e-3, n_prob)
    prefs = np.c_[pref_1d, 1 - pref_1d]

    epo_core = EPOCore(problem.n_var, prefs)
    Jacobian = torch.rand(n_obj, n_prob)
    losses = torch.rand(n_obj)
    alpha_arr = epo_core.get_alpha(Jacobian, losses)
    print()
