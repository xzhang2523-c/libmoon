from .numerics import initialize, normalize_objectives
import numpy as np
import torch


from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.util.ref_dirs import get_reference_directions
from libmoon.solver.mobo.utils.lhs import lhs
from libmoon.solver.mobo.surrogate_models import GaussianProcess
import math
from tqdm import tqdm
from botorch.utils.transforms import unnormalize, normalize
from libmoon.metrics import compute_hv
'''
    Main algorithm framework for  Decomposition-based Multi-objective Bayesian Optimization.

    [1] Liang Zhao and Qingfu Zhang. Hypervolume-Guided Decomposition for Parallel
    Expensive Multiobjective Optimization. IEEE Transactions on Evolutionary
    Computation, 28(2): 432-444, 2024.
'''
class PSLMOBO(object):
    def __init__(self, problem, x_init, MAX_FE, BATCH_SIZE, *, ref_point=None,
                 n_steps=1000, n_pref_update=10, n_candidate=1000):
        initialize(self, problem, x_init, MAX_FE, BATCH_SIZE, ref_point)
        if n_steps < 1 or n_pref_update < self.n_obj or n_candidate < BATCH_SIZE:
            raise ValueError('Need n_steps >= 1, n_pref_update >= n_obj, n_candidate >= BATCH_SIZE')
        self.n_steps, self.n_pref_update, self.n_candidate = n_steps, n_pref_update, n_candidate

    def _train_psl(self):
        pass

    def _batch_selection(self, batch_size):
        pass

    def solve(self):
        self.x, self.y = None, None
        # get initial samples
        x_init = self.bounds[0,...] + (self.bounds[1,...] - self.bounds[0,...]) *  self.x_init
        y_init = self.problem.evaluate(x_init)
        self._record(x_init, y_init)

        hv_dict = {}
        hv_dict[self.n_init] = compute_hv(self.y.detach().cpu().numpy(), self.problem.problem_name, ref_point=self.hv_ref)
        print('Iteration: %d, HV: %.4f' % (0, compute_hv(self.y.detach().cpu().numpy(), self.problem.problem_name, ref_point=self.hv_ref)))

        for i in tqdm(range(self.max_iter)):
            # solution normalization x: [0,1]^d, y: [0,1]^m
            train_x = normalize(self.x, self.bounds)
            min_vals, _ = torch.min(self.y, dim=0)
            max_vals, _ = torch.max(self.y, dim=0)
            train_y = normalize_objectives(self.y)
            self.z =  -0.1*self.y.new_ones((1,self.n_obj))
            self.train_y_nds = train_y[self.idx_nds[0]].clone()

            # train GP surrogate model
            # TODO, train GPs using Gpytorch
            self.gps =  GaussianProcess(self.n_var, self.n_obj)
            self.gps.fit(train_x.detach().cpu().numpy(), train_y.detach().cpu().numpy())

            # intitialize the model and optimizer
            self._train_psl()

            # greedy batch selection
            batch_size = min(self.MAX_FE - self.x.size(0),self.BATCH_SIZE)
            X_new = self._batch_selection(batch_size)
            # observe new values
            new_x = unnormalize(X_new, bounds=self.bounds)
            new_obj = self.problem.evaluate(new_x)
            self._record(new_x, new_obj)
            # self.y: HV
            # print()
            hv_val = compute_hv(self.y.detach().cpu().numpy(), self.problem.problem_name, ref_point=self.hv_ref)
            print('Iteration: %d, HV: %.4f' % ((i+1), hv_val))
            hv_dict[len(self.x)] = hv_val

        res = {}
        res['x'] = self.x.detach().numpy()
        res['y'] = self.y.detach().numpy()
        res['idx_nds'] = self.idx_nds
        # res['idx_nds'] = self.idx_nds
        res['hv'] = hv_dict
        res['hv_ref'] = self.hv_ref.copy()
        return res

    def _record(self, new_x, new_obj):
        if not torch.isfinite(new_obj).all():
            raise ValueError("Problem produced nonfinite objectives")
        # after add new observations
        if self.x is None:
            self.x = new_x.clone()
            self.y = new_obj.clone()
        else:
            self.x = torch.cat((self.x, new_x),dim=0)
            self.y = torch.cat((self.y, new_obj),dim=0)

        # nondominated sorting
        nds = NonDominatedSorting()
        self.idx_nds = nds.do(self.y.detach().cpu().numpy())
