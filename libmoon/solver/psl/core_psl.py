import matplotlib.pyplot as plt
import torch
import numpy as np
from tqdm import tqdm
from libmoon.model.simple import SimplePSLModel
from torch.autograd import Variable
from libmoon.util import get_problem
from libmoon.util.constant import get_problem, FONT_SIZE, get_agg_func
from libmoon.util.gradient import get_moo_Jacobian_batch



class BasePSLSolver:
    def __init__(self, problem, batch_size=256,
                 device=None, lr=1e-3, epoch=1000, solver_name='agg_tche', use_es=False, *,
                 svh_alpha=0.1, svh_local=True, svh_ideal=None):
        self.problem = problem
        self.batch_size = batch_size
        self.device = torch.device(device if device is not None else ('cuda' if torch.cuda.is_available() else 'cpu'))
        if use_es:
            raise NotImplementedError('use_es is not implemented by BasePSLSolver')
        self.epoch = epoch
        self.model = SimplePSLModel(problem).to(self.device)
        self.use_es = use_es
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.solver_name = solver_name
        self.svh_alpha, self.svh_local, self.svh_ideal = svh_alpha, svh_local, svh_ideal
        self.is_agg = True if self.solver_name.startswith('agg') else False
        self.agg = solver_name.split('_')[1] if self.is_agg else None
        self.n_obj, self.n_var = problem.n_obj, problem.n_var

    def solve(self, callback=None):
        loss_history = []
        self.diagnostics = {'epo_lp_fallbacks': 0, 'pmgda_lp_fallbacks': 0,
                            'pmgda_lp_nonoptimal': 0}
        for _ in tqdm(range(self.epoch)):
            prefs = torch.Tensor(np.random.dirichlet(np.ones(self.n_obj),
                                                     self.batch_size)).to(self.device)
            # shape: (batch_size, n_obj)
            xs = self.model(prefs)
            # shape: (batch_size, n_var)
            fs = self.problem.evaluate(xs)
            fs_detach = fs.detach()
            # shape: (batch_size, n_obj)

            # if self.use_es:
            #     # Part 1. Estimating term A.
            #     agg_func = agg_dict[args.agg]
            #     fs_var = Variable(fs, requires_grad=True)
            #     g = agg_func(fs_var, prefs)
            #     loss_g = torch.mean(g)
            #     loss_history.append(loss_g.cpu().detach().numpy())
            #     g.sum().backward()
            #     termA = (fs_var.grad).unsqueeze(1)
            #     # Part 2. Estimating term B.
            #     termB = ES_gradient_estimation_batch(problem, xs.cpu().detach().numpy())
            #     termB = torch.Tensor(termB).to(args.device)
            #     xs = model(prefs)
            #     res = termA @ termB
            #     loss = torch.mean(res @ xs.unsqueeze(2))
            #     optimizer.zero_grad()
            #     loss.backward()
            #     optimizer.step()
            # else:
            if self.is_agg:
                agg_func = get_agg_func(self.agg)
                g = agg_func(fs, prefs)
                loss = torch.mean(g)
            elif self.solver_name in ('svh_psl', 'svh-psl', 'svh'):
                from .svh import svh_loss
                # Direct differentiable variant. The separate SVHPSLSolver
                # handles expensive evaluations with a GP and greedy HVI.
                loss = svh_loss(fs, prefs, self.svh_ideal, alpha=self.svh_alpha, local=self.svh_local)
            elif self.solver_name in ['epo', 'pmgda']:
                xs_var = xs.detach().requires_grad_(True)
                fs_var = self.problem.evaluate(xs_var)
                # Use core_epo_cls
                Jacobian_arr = get_moo_Jacobian_batch(xs_var, fs_var, self.n_obj)
                # shape: (batch_size, n_obj, n_var)
                if self.solver_name == 'epo':
                    from libmoon.solver.gradient.methods.epo_solver import EPOCore
                    core_solver = EPOCore(n_var=self.n_var, prefs=prefs)
                else:
                    from libmoon.solver.gradient.methods.pmgda_solver import PMGDACore
                    core_solver = PMGDACore(n_var=self.n_var, prefs=prefs)

                alpha_arr = torch.stack([core_solver.get_alpha(Jacobian_arr[idx], fs_detach[idx], idx)
                                         for idx in range(self.batch_size)]).to(self.device)
                if self.solver_name == 'epo':
                    self.diagnostics['epo_lp_fallbacks'] += sum(lp.fallback_count for lp in core_solver.epo_lp_arr)
                else:
                    self.diagnostics['pmgda_lp_fallbacks'] += core_solver.diagnostics['lp_fallbacks']
                    self.diagnostics['pmgda_lp_nonoptimal'] += core_solver.diagnostics['lp_nonoptimal']
                # shape: (batch_size, n_obj)
                loss = torch.mean(alpha_arr * fs)

            else:
                assert False, '{} Not implemented yet'.format(self.solver_name)

            if not torch.isfinite(loss):
                raise FloatingPointError(f'{self.solver_name}: non-finite loss')
            loss_history.append(loss.cpu().detach().numpy())
            self.optimizer.zero_grad()

            loss.backward()
            # gradient clip here
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1)
            self.optimizer.step()
            if callback is not None:
                callback(len(loss_history), self.model, float(loss.detach().cpu()))

        return self.model, loss_history
