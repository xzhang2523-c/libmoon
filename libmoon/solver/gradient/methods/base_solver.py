import matplotlib.pyplot as plt
from torch.autograd import Variable
from torch.optim import SGD, Adam
from libmoon.util.constant import get_agg_func, solution_eps, get_hv_ref
import torch
from pymoo.indicators.hv import HV
import numpy as np
from libmoon.util.gradient import get_moo_Jacobian_batch
from libmoon.model.simple import PFLModel
from libmoon.util.prefs import pref2angle, angle2pref, get_uniform_pref
import os
from numbers import Integral
from libmoon.metrics.metrics import compute_lmin
from torch import Tensor
criterion = torch.nn.MSELoss()
from tqdm import tqdm

def umod_train_pfl_model(folder_name, update_idx, pfl_model, pfl_optimizer,
                    criterion, prefs, y, pfl_epoch=2000):
    parameter = next(pfl_model.parameters())
    prefs = torch.as_tensor(prefs, dtype=parameter.dtype, device=parameter.device)
    y = torch.as_tensor(y, dtype=parameter.dtype, device=parameter.device)
    prefs_angle = pref2angle(prefs)
    loss_arr = []
    for _ in range(pfl_epoch):
        y_hat = pfl_model(prefs_angle)
        loss = criterion(y_hat, y)
        loss_arr.append(loss.item())
        pfl_optimizer.zero_grad()
        loss.backward()
        pfl_optimizer.step()
    fig = plt.figure()
    plt.plot(loss_arr)
    plt.xlabel('Iteration')
    plt.ylabel('PFL Loss')
    fig_name = os.path.join(folder_name, 'loss_{}.pdf'.format(update_idx) )
    plt.savefig(fig_name)
    plt.close()
    print('Save to {}'.format(fig_name))
    return pfl_model

def umod_adjust_pref(prefs, pfl_model, n_adjust_epoch, main_epoch_idx, folder_name):
    parameter = next(pfl_model.parameters())
    prefs_angle = pref2angle(torch.as_tensor(prefs, dtype=parameter.dtype, device=parameter.device))
    prefs_angle_var = Variable(prefs_angle, requires_grad=True)
    optimizer = Adam([prefs_angle_var], lr=1e-3)
    lmin_arr = []
    for _ in range(n_adjust_epoch):
        y_pred = pfl_model(prefs_angle_var)
        lmin_val = compute_lmin(y_pred)
        optimizer.zero_grad()
        (-lmin_val).backward()   # To max the pairwise distance.
        optimizer.step()
        # mTche divides by each preference component. Keep adapted angles
        # strictly inside the quadrant rather than producing a zero weight.
        angle_eps = torch.finfo(prefs_angle_var.dtype).eps
        with torch.no_grad():
            prefs_angle_var.clamp_(angle_eps, np.pi / 2 - angle_eps)
        lmin_arr.append(lmin_val.item())
    fig = plt.figure()
    plt.plot(lmin_arr)
    plt.xlabel('Iteration')
    plt.ylabel('Lmin')
    fig_name = os.path.join(folder_name, 'lmin_{}.pdf'.format(main_epoch_idx) )
    plt.savefig(fig_name)
    plt.close()
    print('Save to {}'.format(fig_name))
    return angle2pref(prefs_angle_var.data)

class AggCore():
    def __init__(self, prefs, agg_name='ls'):
        self.core_name = 'AggCore'
        self.agg_name = agg_name
        self.prefs = prefs

    def get_alpha(self, Jacobian, losses, idx=None):
        if self.agg_name.lower() == 'ls':
            return torch.as_tensor(self.prefs if idx is None else self.prefs[idx],
                                   dtype=Jacobian.dtype, device=Jacobian.device)
        else:
            assert False, 'Has not implemented.'

class RandomCore:
    def __init__(self, n_var=None, prefs=None):
        self.core_name = 'RandomCore'

    def get_alpha(self, Jacobian, losses, idx=None):
        weights = torch.rand(len(losses), dtype=Jacobian.dtype, device=Jacobian.device)
        return weights / weights.sum()


class GradBaseSolver:
    def __init__(self, step_size, epoch, tol, core_solver, verbose=False, hv_ref=None, *, record_history=True):
        self.step_size = step_size
        self.epoch = epoch
        self.tol = tol
        self.verbose = verbose
        if type(record_history) is not bool:
            raise ValueError('record_history must be a bool')
        self.record_history = record_history
        self.hv_ref = None if hv_ref is None else np.array(hv_ref, dtype=float, copy=True)
        if tol is not None and (not np.isfinite(tol) or tol < 0):
            raise ValueError('tol must be None or a finite nonnegative step tolerance')
        if isinstance(epoch, bool) or not isinstance(epoch, Integral) or epoch < 0:
            raise ValueError('epoch must be a nonnegative integer')
        if not np.isfinite(step_size) or step_size < 0:
            raise ValueError('step_size must be finite and nonnegative')
        self.jacobian_backend = "auto"
        self.history_timing = 'pre_update'
        self.core_solver = core_solver
        self.solver_name = getattr(self, 'solver_name', core_solver.core_name)
        self.is_agg = (self.core_solver.core_name == 'AggCore')
        try:
            self.agg_name = self.core_solver.agg_name
        except:
            pass

    def _evaluate_objectives(self, problem, x, context, *, expected_rows=None, check_finite=True):
        values = problem.evaluate(x)
        rows = self.n_prob if expected_rows is None else expected_rows
        if (not isinstance(values, torch.Tensor) or not values.is_floating_point()
                or values.shape != (rows, self.n_obj) or values.device != x.device):
            raise ValueError(f'{self.solver_name}: objectives must be a floating Tensor with '
                             f'shape ({rows}, {self.n_obj}) on the decision device')
        if check_finite and not torch.isfinite(values).all():
            raise FloatingPointError(f'{self.solver_name}: non-finite objectives {context}')
        if self.core_solver.core_name == 'EPOCore' and (values <= 0).any():
            raise ValueError(f'EPO objectives must be strictly positive {context}')
        return values

    def solve(self, problem, x, prefs):
        '''
            :param problem:
            :param x:
            :return:
                x and y are matching post-update results as NumPy arrays.
                y_history and hv_history contain pre-update observations, one
                per performed update. tol stops on the maximum absolute projected
                decision change across all particles; None/0 requests a fixed budget.
                This is a step-stagnation criterion, not a Pareto optimality certificate.
                The caller's initial x is not modified.
                record_history=False disables optional y/HV/step-norm histories;
                those lists are empty, while final results and stopping checks remain.
        '''
        xs_var = torch.as_tensor(x).detach().clone()
        if (xs_var.ndim != 2 or xs_var.shape[0] == 0 or xs_var.shape[1] != problem.n_var
                or not xs_var.is_floating_point() or not torch.isfinite(xs_var).all()):
            raise ValueError('x must be a finite floating matrix with shape (K, n_var), K > 0')
        pref_values = torch.as_tensor(prefs)
        if (pref_values.shape != (xs_var.shape[0], problem.n_obj)
                or not torch.isfinite(pref_values).all()):
            raise ValueError('preferences must be finite with shape (K, n_obj), matching x rows')
        self.n_prob, self.n_obj = pref_values.shape
        lower = upper = None
        if hasattr(problem, 'lbound') or hasattr(problem, 'ubound'):
            if not (hasattr(problem, 'lbound') and hasattr(problem, 'ubound')):
                raise ValueError('problem must supply both lower and upper bounds')
            lower = torch.as_tensor(problem.lbound, dtype=xs_var.dtype, device=xs_var.device)
            upper = torch.as_tensor(problem.ubound, dtype=xs_var.dtype, device=xs_var.device)
            if (lower.shape not in ((), (problem.n_var,)) or upper.shape not in ((), (problem.n_var,))
                    or not torch.isfinite(lower).all() or not torch.isfinite(upper).all()
                    or (lower > upper).any()):
                raise ValueError('bounds must be finite ordered scalars or n_var vectors')
            # Keep the usual interior margin without reversing narrow/fixed boxes.
            margin = torch.clamp((upper - lower) / 2, max=solution_eps)
            lower, upper = lower + margin, upper - margin
        xs_var.requires_grad_(True)

        if self.solver_name == 'UMOD':
            self.pfl_model = PFLModel(n_obj=problem.n_obj).to(dtype=x.dtype, device=x.device)
            self.pfl_optimizer = torch.optim.Adam(self.pfl_model.parameters(), lr=1e-3)

        optimizer = Adam([xs_var], lr=self.step_size)
        hv_ref = get_hv_ref(problem.problem_name, problem.n_obj) if self.hv_ref is None else self.hv_ref.copy()
        if hv_ref.shape != (problem.n_obj,) or not np.isfinite(hv_ref).all():
            raise ValueError('hv_ref must be a finite vector matching n_obj')
        ind = HV(ref_point=hv_ref) if self.record_history else None
        hv_arr, y_arr, step_norms = [], [], []
        stop_reason = "max_epochs"

        # For UMOD solver, we need to store (pref, y) pairs.
        pref_y_pairs = []
        if self.verbose:
            iteration_container = tqdm(range(self.epoch))
        else:
            iteration_container = range(self.epoch)

        for epoch_idx in iteration_container:
            fs_var = self._evaluate_objectives(problem, xs_var, f'at epoch {epoch_idx}')
            # PMTL and UMOD consume objectives on the host as part of the method.
            # Other solvers need no host objective copy for optional recording.
            y_np = None
            if self.record_history or self.core_solver.core_name == 'PMTLCore' or self.solver_name == 'UMOD':
                y_np = fs_var.detach().cpu().numpy().copy()
            if self.record_history and self.history_timing == 'pre_update':
                y_arr.append(y_np)
                hv_arr.append(ind.do(y_np))
            y_detach = fs_var.detach()
            optimizer.zero_grad()

            if self.is_agg or self.solver_name == 'UMOD':
                agg_func = get_agg_func(self.agg_name)
                agg_val = agg_func(fs_var, torch.as_tensor(prefs, dtype=fs_var.dtype, device=fs_var.device))
                torch.sum(agg_val).backward()
            else:
                Jacobian_array = get_moo_Jacobian_batch(
                    xs_var, fs_var, self.n_obj, problem=problem, jacobian_backend=self.jacobian_backend)
                if self.core_solver.core_name == 'GradientCallbackCore':
                    xs_var.grad = self.core_solver.get_gradient(Jacobian_array, xs_var, fs_var, epoch_idx)
                elif self.core_solver.core_name in ('MOOSVGDCore', 'MosTCore'):
                    xs_var.grad = self.core_solver.get_gradient(Jacobian_array, xs_var, fs_var)
                else:
                    if self.core_solver.core_name == 'MGDAUBCore':
                        alpha_array = self.core_solver.get_alpha_batch(Jacobian_array, y_detach)
                    elif self.core_solver.core_name in ['EPOCore', 'PMGDACore', 'RandomCore']:
                        alpha_array = torch.stack(
                            [torch.as_tensor(self.core_solver.get_alpha(Jacobian_array[idx], y_detach[idx], idx),
                                             dtype=fs_var.dtype, device=fs_var.device) for idx in
                             range(self.n_prob)])
                    elif self.core_solver.core_name in ['PMTLCore', 'GradHVCore']:
                        if self.core_solver.core_name == 'GradHVCore':
                            alpha_array = self.core_solver.get_alpha_array(y_detach)
                        elif self.core_solver.core_name == 'PMTLCore':
                            alpha_array = self.core_solver.get_alpha_array(Jacobian_array, y_np, epoch_idx)
                        else:
                            assert False, 'Unknown core_name:{}'.format(self.core_solver.core_name)
                    else:
                        assert False, 'Unknown core_name'
                    alpha_array = torch.as_tensor(alpha_array, dtype=fs_var.dtype, device=fs_var.device)
                    if self.core_solver.core_name in ('EPOCore', 'MGDAUBCore', 'PMGDACore'):
                        # Apply the exact per-point Jacobian used to construct and
                        # certify the core direction, excluding cross-row derivatives.
                        xs_var.grad = (alpha_array.detach().to(Jacobian_array)[..., None]
                                       * Jacobian_array).sum(dim=1).detach()
                    else:
                        torch.sum(alpha_array.detach() * fs_var).backward()

            if xs_var.grad is None or not torch.isfinite(xs_var.grad).all():
                raise RuntimeError('Optimizer produced a nonfinite update gradient or no gradient')
            previous_x = xs_var.detach().clone()
            optimizer.step()



            with torch.no_grad():
                if lower is not None:
                    xs_var.clamp_(lower, upper)
                if problem.problem_name == 'MOKL':
                    xs_var.clamp_(min=0)
                    total = xs_var.sum(dim=1, keepdim=True)
                    xs_var.copy_(torch.where(total > 0, xs_var / total.clamp_min(torch.finfo(xs_var.dtype).tiny),
                                             torch.full_like(xs_var, 1 / xs_var.shape[1])))
            step_norm = float((xs_var.detach() - previous_x).abs().max())
            if not np.isfinite(step_norm):
                raise RuntimeError('Optimizer produced a nonfinite update')
            if self.record_history:
                step_norms.append(step_norm)
                if self.history_timing == 'post_update':
                    with torch.no_grad():
                        updated_y = self._evaluate_objectives(problem, xs_var, 'after update').detach().cpu().numpy().copy()
                    if not np.isfinite(updated_y).all():
                        raise FloatingPointError('Non-finite updated objectives')
                    y_arr.append(updated_y)
                    hv_arr.append(ind.do(updated_y))
            if self.tol is not None and self.tol > 0 and step_norm <= self.tol:
                stop_reason = 'step_tolerance'
                break

            if self.solver_name == 'UMOD':
                if epoch_idx % self.pfl_train_epoch == 0 and epoch_idx != 0:
                    pref_y_pairs.append((prefs, y_np))
                    print('Pair len: {}'.format(len(pref_y_pairs)) )
                    prefs_np = prefs.detach().cpu().numpy()
                    plt.scatter(prefs_np[:,0], prefs_np[:,1])
                    plt.scatter(y_np[:,0], y_np[:,1])
                    # train the relationship between prefs_np and y_np
                    prefs_all = torch.cat([torch.as_tensor(pair[0], device=xs_var.device) for pair in pref_y_pairs], axis=0)
                    y_all = torch.cat([torch.as_tensor(pair[1], device=xs_var.device) for pair in pref_y_pairs], axis=0)

                    umod_train_pfl_model(
                        folder_name=self.folder_name,
                        update_idx=epoch_idx,
                        pfl_model=self.pfl_model,
                        pfl_optimizer=self.pfl_optimizer,
                        criterion=criterion,
                        prefs=prefs_all,
                        y=y_all,
                        pfl_epoch=getattr(self, 'pfl_fit_epoch', 2000)
                    )     # Use all historical data to train the model.

                    prefs_new = umod_adjust_pref(prefs, pfl_model=self.pfl_model, n_adjust_epoch=self.pref_adjust_epoch,
                                                 main_epoch_idx=epoch_idx, folder_name=self.folder_name)

                    pref_test = get_uniform_pref(n_prob=100, dtype='Tensor')
                    y_test = self.pfl_model(pref2angle(pref_test.to(xs_var)))
                    y_test_np = y_test.detach().cpu().numpy()
                    for (pp, yy) in zip(prefs_np, y_np):
                        plt.plot([pp[0], yy[0]], [pp[1], yy[1]], color='grey', linestyle='dashed')
                    plt_umod = False
                    if plt_umod:
                        plt.scatter(y_test_np[:, 0], y_test_np[:, 1])
                        plt.scatter(prefs_new[:,0], prefs_new[:,1], label='New prefs')
                        plt.legend()
                        plt.show()
                    prefs = prefs_new
        res = {}
        res['x'] = xs_var.detach().cpu().numpy().copy()
        with torch.no_grad():
            res['y'] = self._evaluate_objectives(problem, xs_var, 'at final state').detach().cpu().numpy().copy()
        res['hv_history'] = hv_arr
        res['y_history'] = y_arr
        if not np.isfinite(res['y']).all():
            raise FloatingPointError('Non-finite final objectives')
        res['n_iter'] = epoch_idx + 1 if self.epoch else 0
        res['stop_reason'] = stop_reason
        res['step_norm_history'] = step_norms
        res['hv_ref'] = hv_ref.copy()
        res['record_history'] = self.record_history
        res['history_timing'] = self.history_timing
        return res


class GradAggSolver(GradBaseSolver):
    def __init__(self, problem, prefs, step_size=1e-3, n_epoch=500, tol=None,
                 agg_name='LS', folder_name=None, *, record_history=True, hv_ref=None):

        self.folder_name = folder_name
        self.step_size=step_size
        self.n_epoch = n_epoch
        self.tol=tol
        self.problem = problem
        self.prefs = prefs
        self.solver_name = 'GradAgg'
        self.core_solver = AggCore(prefs, agg_name)
        super().__init__(step_size, n_epoch, tol, core_solver=self.core_solver,
                         record_history=record_history, hv_ref=hv_ref)

    def solve(self, x_init):
        return super().solve(self.problem, x_init, self.prefs)
