from libmoon.solver.gradient.methods.base_solver import GradBaseSolver

from importlib.resources import files
import os
from torch.optim import SGD
from tqdm import tqdm
from pymoo.indicators.hv import HV
import math
import torch
from cvxopt import matrix, solvers
solvers.options['show_progress'] = False
import numpy as np
from torch import nn
from torch.autograd import Variable
from torch import Tensor
from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda
from libmoon.solver.gradient.methods.core.lp_validation import validate_lp_solution, scale_lp, DEFAULT_LP_SCALING
from libmoon.util.constant import solution_eps, get_hv_ref
from libmoon.util.ray_boundary import ray_band_state

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
import json

class PMGDACore():
    def __init__(self, n_var, prefs, sigma=None, h_tol=None, *, lp_scaling=DEFAULT_LP_SCALING):
        '''
            Input:
            n_var: int, number of variables.
            prefs: (n_prob, n_obj).
        '''
        self.core_name = 'PMGDACore'
        self.lp_scaling = lp_scaling
        pref_values = torch.as_tensor(prefs)
        if (pref_values.ndim != 2 or pref_values.shape[0] == 0 or pref_values.shape[1] < 2
                or not torch.isfinite(pref_values).all() or (pref_values < 0).any()
                or not (pref_values > 0).any(dim=1).all()):
            raise ValueError('PMGDA preferences must be finite nonnegative nonzero rows (K, m), m >= 2')
        self.prefs = prefs
        self.n_prob, self.n_obj = prefs.shape[0], prefs.shape[1]
        self.n_var = n_var

        self.config_name = files('libmoon').joinpath('config/pmgda.json')
        with self.config_name.open('r', encoding='utf-8') as json_file:
            self.config = json.load(json_file)
        self.h_eps = self.config['h_eps'] if h_tol is None else h_tol
        self.sigma = self.config['sigma'] if sigma is None else sigma
        _validate_parameters(self.h_eps, self.sigma)
        self.diagnostics = {'lp_calls': 0, 'lp_fallbacks': 0, 'lp_nonoptimal': 0,
                            'lp_failures': 0, 'prediction_steps': 0,
                            'qp_calls': 0, 'qp_restarts': 0, 'qp_nonoptimal': 0}

    def get_alpha(self, Jacobian, losses, idx):
        '''
            Input:
            Jacobian: (n_obj, n_var), torch.Tensor
            losses: (n_obj,), torch.Tensor
            idx: int
        '''
        # (1) get the constraint value
        losses_var = losses.detach().clone().requires_grad_(True)
        h_var = constraint(losses_var, pref=self.prefs[idx])
        h_val = h_var.detach().cpu().clone().numpy()
        Jacobian_h_losses = torch.autograd.grad(h_var.sum(), losses_var)[0].detach()
        # shape: (n_obj)
        # constraint() uses the loss dtype/device for its ray; use that same
        # represented ray for the exact boundary comparison as well.
        gate_pref = torch.as_tensor(self.prefs[idx], dtype=losses.dtype, device=losses.device)
        h_value, inside, _ = ray_band_state(losses, gate_pref, self.h_eps, float(h_val.item()))
        alpha = solve_pmgda(Jacobian, Jacobian_h_losses, h_value, self.h_eps, self.sigma,
                            diagnostics=self.diagnostics, lp_scaling=self.lp_scaling,
                            within_band=inside)
        return alpha

def get_nn_pmgda_componets(loss_vec, pref):
    '''
        return: h_val, grad_h, J_hf
    '''
    # Here, use a single small bp graph
    loss_vec_var = Variable(loss_vec, requires_grad=True)
    h = constraint(loss_vec_var, pref=pref )
    h.backward()
    J_hf = loss_vec_var.grad
    h_val = h.detach().clone().item()
    # grad_h = J_hf @ Jacobian?
    return h_val, J_hf

def ts_to_np(grad_arr):
    g_np_arr = [0] * len(grad_arr)
    for idx, g_ts in enumerate(grad_arr):
        g_np_arr[idx] = g_ts.detach().clone().cpu().numpy()[0]
    return np.array(g_np_arr)

def pbi(f, lamb):
    ray = torch.as_tensor(lamb, dtype=f.dtype, device=f.device)
    if f.ndim != 1 or ray.shape != f.shape or not torch.isfinite(f).all() or not torch.isfinite(ray).all():
        raise ValueError('PMGDA losses and preference must be matching finite vectors')
    if (ray < 0).any() or not (ray > 0).any():
        raise ValueError('PMGDA preference must be nonnegative and nonzero')
    return ray_components(f, ray)


def ray_components(losses, prefs):
    """PBI components for a vector or a batch of matching, validated rows."""
    unit = prefs / torch.linalg.vector_norm(prefs, dim=-1, keepdim=True)
    along = losses @ unit if losses.ndim == 1 else (losses * unit).sum(-1)
    distance = torch.linalg.vector_norm(losses - along.unsqueeze(-1) * unit, dim=-1)

    # Normalizing the ray can leave a tiny residual at exact alignment.
    # Differentiating its norm would invent a constraint normal. Select
    # the zero subgradient only for exactly collinear represented inputs.
    with torch.no_grad():
        scale = losses.abs().amax(dim=-1).clamp_min(1)
        near = (distance > 0) & (distance <= 64 * torch.finfo(losses.dtype).eps * scale)
        candidates = torch.nonzero(near.reshape(-1)).flatten().tolist()
    if candidates:
        aligned = torch.zeros_like(distance, dtype=torch.bool)
        for i in candidates:
            _, exact, _ = ray_band_state(losses.reshape(-1, losses.shape[-1])[i],
                                         prefs.reshape(-1, prefs.shape[-1])[i], 0.,
                                         float(distance.detach().reshape(-1)[i]))
            aligned.reshape(-1)[i] = exact
        distance = distance.masked_fill(aligned, 0.)
    return along, distance


def constraint(loss_arr, pref=Tensor([0, 1])):
    '''
        # Just consider two types of constraints.
        # -- Type (1), the `exact' constraint.
        # -- Type (2), the `ROI' constraint.
    '''
    pref = torch.as_tensor(pref, dtype=loss_arr.dtype, device=loss_arr.device)
    constraint_mtd = 'pbi'
    if constraint_mtd == 'cel':
        eps = 1e-3
        loss_arr_0 = torch.clip(loss_arr / torch.sum(loss_arr), eps)
        res = torch.sum(loss_arr_0 * torch.log(loss_arr_0 / pref)) + torch.sum(
            pref * torch.log(pref / loss_arr_0))
        d2 = res.unsqueeze(0)
    elif constraint_mtd == 'cos':
        cos = nn.CosineSimilarity(dim=1, eps=1e-6)
        pref_ts = pref.to(loss_arr.device)
        d2 = (1 - cos(loss_arr.unsqueeze(0), pref_ts.unsqueeze(0)))
    else:
        _, d2 = pbi(loss_arr, pref)
        d2 = d2.unsqueeze(0)
    return d2

def cosmos(losses, pref, coeff=5.0):
    if type(pref) == np.ndarray:
        pref = Tensor(pref)
    d1 = losses @ pref
    d2 = losses @ pref / torch.norm(losses) / torch.norm(pref)
    return d1 - coeff * d2

def get_cosmos_Jhf(loss, pref):
    loss = Variable(Tensor(loss), requires_grad=True)
    cosmos_loss = cosmos(loss, pref)
    cosmos_loss.backward()
    Jhf = loss.grad.detach().clone().cpu().numpy()
    return Jhf

def _validate_parameters(h_tol, sigma):
    if not np.isfinite(h_tol) or h_tol < 0 or not np.isfinite(sigma) or not 0 < sigma <= 1:
        raise ValueError('PMGDA requires finite h_tol >= 0 and 0 < sigma <= 1')


def _certify_direction(alpha, jacobian, reference, *, normalization=1., tangent=None):
    """Check represented coefficients and caller-dtype gradient combinations.

    Tolerance is relative to the intended direction, never to the large terms
    which may cancel in alpha @ J. A finite alpha alone is not a certificate.
    """
    if not torch.isfinite(alpha).all():
        raise RuntimeError('PMGDA coefficients overflowed caller dtype')
    j = jacobian.detach()
    represented = (alpha.detach().double().cpu().numpy()
                   @ (j.double().cpu().numpy() / normalization))
    caller = torch.stack((alpha @ j, (alpha[:, None] * j).sum(dim=0)))
    actual = caller.detach().double().cpu().numpy() / normalization
    reference = np.asarray(reference, dtype=np.float64)
    tolerance = max(1e-7, 16 * torch.finfo(j.dtype).eps)
    limit = tolerance * max(1., float(np.max(np.abs(reference))))
    for direction in (represented, *actual):
        if (not np.isfinite(direction).all()
                or np.max(np.abs(direction - reference)) > limit):
            raise RuntimeError('PMGDA numerical precision cannot reconstruct the certified direction')
        if tangent is not None and abs(tangent @ direction) > limit:
            raise RuntimeError('PMGDA numerical precision violates the normalized tangent constraint')
    return alpha


def prediction_coefficients(jacobian, constraint_derivative, *, diagnostics=None):
    """Return alpha with descent direction -alpha @ J; alpha need not be simplex."""
    j = jacobian.detach().double().cpu().numpy()
    c = torch.as_tensor(constraint_derivative).detach().double().cpu().numpy()
    if j.ndim != 2 or min(j.shape) < 1 or c.shape != (len(j),):
        raise ValueError('Expected J[m,n] and constraint derivative[m]')
    if not np.isfinite(j).all() or not np.isfinite(c).all():
        raise ValueError('Nonfinite PMGDA prediction input')
    scale = np.max(np.abs(j))
    if scale == 0:
        return torch.full((len(j),), 1/len(j), dtype=jacobian.dtype, device=jacobian.device)
    j = j / scale  # common scale preserves the optimization problem
    cscale = np.max(np.abs(c))
    c = c/cscale if cscale else c
    g = c @ j
    gn = np.linalg.norm(g)
    if gn == 0 and np.any(g != 0):
        # A represented nonzero tangent must not become unconstrained MGDA
        # merely because squaring its entries underflows in the norm.
        gscale = np.max(np.abs(g))
        scaled_norm = np.linalg.norm(g / gscale)
        gn = gscale * scaled_norm
        u = (g / gscale) / scaled_norm
    else:
        u = g/gn if gn else np.zeros_like(g)
    projected = j - (j @ u)[:, None]*u
    pscale = np.max(np.abs(projected))
    rows = projected/pscale if pscale else projected
    m = len(j)
    if m == 1:
        mu = np.ones(1)
    elif m == 2:
        difference = rows[0]-rows[1]
        den = difference @ difference
        weight = np.clip(-(rows[1] @ difference)/den, 0, 1) if den else .5
        mu = np.array([weight, 1-weight])
    elif pscale == 0:
        mu = np.full(m, 1/m)
    else:
        q = rows @ rows.T
        # Rank-deficient Gram matrices can cycle with either initializer.
        # Try the feasible start first, then one default-start solve on unknown;
        # both attempts solve the same QP and require the same certificate.
        initial_mu = np.full(m, 1/m)
        initial_gradient = q @ initial_mu
        initial_multiplier = 1. - float(initial_gradient.min())
        initial = dict(x=matrix(initial_mu), s=matrix(initial_mu),
                       y=matrix(initial_multiplier),
                       z=matrix(initial_gradient + initial_multiplier))
        args = (matrix(q), matrix(np.zeros(m)), matrix(-np.eye(m)),
                matrix(np.zeros(m)), matrix(np.ones((1,m))), matrix(1.))
        options = {'show_progress':False, 'abstol':1e-12, 'reltol':1e-10,
                   'feastol':1e-10, 'maxiters':200}
        if diagnostics is not None:
            diagnostics['qp_calls'] = diagnostics.get('qp_calls', 0) + 1
        result = solvers.qp(*args, initvals=initial, options=options)
        if result['status'] == 'unknown':
            if diagnostics is not None:
                diagnostics['qp_nonoptimal'] = diagnostics.get('qp_nonoptimal', 0) + 1
                diagnostics['qp_restarts'] = diagnostics.get('qp_restarts', 0) + 1
                diagnostics['qp_calls'] += 1
            result = solvers.qp(*args, options=options)
        if result['status'] != 'optimal' or result['x'] is None:
            if diagnostics is not None:
                diagnostics['qp_nonoptimal'] = diagnostics.get('qp_nonoptimal', 0) + 1
            raise RuntimeError('PMGDA tangent QP failed: '+result['status'])
        mu = np.asarray(result['x']).ravel()
    v = mu @ rows
    gap = v @ v - np.min(rows @ v)
    if not np.isfinite(mu).all() or mu.min() < -1e-8 or abs(mu.sum()-1)>1e-8 or gap>2e-7:
        raise RuntimeError('PMGDA tangent QP failed simplex/optimality certificate')
    alpha = mu - ((mu @ j) @ u)/gn*c if gn else mu
    # Reconstruction is essential: the caller combines original, unprojected rows.
    if not np.allclose(alpha @ j, mu @ projected, rtol=1e-7, atol=1e-9):
        raise RuntimeError('PMGDA tangent coefficient reconstruction failed')
    result = torch.as_tensor(alpha, dtype=jacobian.dtype, device=jacobian.device)
    return _certify_direction(result, jacobian, mu @ projected,
                              normalization=scale, tangent=u if gn else None)


def solve_pmgda(Jacobian, Jacobian_h_losses, h_val, h_tol, sigma, diagnostics=None, *,
                lp_scaling=DEFAULT_LP_SCALING, within_band=None):
    """Tangent prediction QP / correction LP over the unit-gradient convex hull."""
    _validate_parameters(h_tol, sigma)
    h_val = float(np.asarray(h_val).item())
    if not np.isfinite(h_val) or h_val < 0:
        raise ValueError('PMGDA constraint value must be finite and nonnegative')
    jac = Jacobian.detach()
    jhf = torch.as_tensor(Jacobian_h_losses, dtype=jac.dtype, device=jac.device).detach()
    if jac.ndim != 2 or jhf.shape != (jac.shape[0],) or not torch.isfinite(jac).all() or not torch.isfinite(jhf).all():
        raise ValueError('PMGDA requires finite Jacobian and matching constraint derivatives')
    if within_band is not None and not isinstance(within_band, (bool, np.bool_)):
        raise ValueError('within_band must be a boolean when supplied')
    in_prediction = h_val <= h_tol if within_band is None else bool(within_band)
    if in_prediction:
        if diagnostics is not None:
            diagnostics['prediction_steps'] += 1
        return prediction_coefficients(jac, jhf, diagnostics=diagnostics)
    grad_h = jhf @ jac
    if torch.linalg.vector_norm(grad_h).item() == 0:
        raise RuntimeError('PMGDA cannot correct an unsatisfied constraint with zero constraint gradient')
    gradients = torch.cat((jac, grad_h.unsqueeze(0)))
    norms = torch.linalg.vector_norm(gradients, dim=1)
    safe_norms = torch.where(norms > 0, norms, torch.ones_like(norms))
    unit = gradients / safe_norms[:, None]
    products = (gradients.double() @ unit.double().T).cpu().numpy()
    m = jac.shape[0]
    a1 = np.c_[-products, np.r_[-np.ones(m), 0.]]
    a2 = np.c_[-np.eye(m+1), np.zeros(m+1)]
    a = matrix(np.vstack((a1, a2)))
    b = matrix(np.r_[np.zeros(m), -sigma * float(norms[-1]), np.zeros(m+1)])
    equality = matrix(np.r_[np.ones(m+1), 0.].reshape(1,-1))
    objective = matrix(np.r_[np.zeros(m+1), 1.])
    solve_args = (objective, a, b, equality, matrix(1.))
    if lp_scaling:
        scaled = scale_lp(np.asarray(objective).ravel(),np.asarray(a),np.asarray(b).ravel(),
                          np.asarray(equality),np.array([1.]))
        solve_args = tuple(matrix(v) for v in scaled)
    # Dual simplex can fail to factorize a basis or return infeasible weights
    # despite an optimal status. In either case, try primal simplex once on the
    # identical LP. Only an optimal result certified at the original tolerance
    # may be used; infeasibility statuses and a second failure remain errors.
    for attempt, method in enumerate(('GLP_DUAL', 'GLP_PRIMAL')):
        if diagnostics is not None:
            diagnostics['lp_calls'] = diagnostics.get('lp_calls', 0) + 1
            if attempt:
                diagnostics['lp_fallbacks'] = diagnostics.get('lp_fallbacks', 0) + 1
        try:
            result = solvers.lp(*solve_args, solver='glpk',
                                options={'glpk': {'msg_lev': 'GLP_MSG_OFF',
                                                 'meth': method,
                                                 'tol_bnd': 1e-9, 'tol_dj': 1e-9}})
        except (ValueError, ArithmeticError) as error:
            if diagnostics is not None:
                diagnostics['lp_failures'] = diagnostics.get('lp_failures', 0) + 1
            raise RuntimeError('PMGDA correction LP failed') from error
        if result['status'] != 'optimal' or result['x'] is None:
            if diagnostics is not None:
                diagnostics['lp_nonoptimal'] = diagnostics.get('lp_nonoptimal', 0) + 1
            if attempt == 0 and result['status'] == 'unknown':
                continue
            raise RuntimeError(f"PMGDA correction LP failed: {result['status']}")
        solution = np.asarray(result['x']).ravel()
        try:
            certificate = validate_lp_solution(solution, m+2, np.asarray(a), np.asarray(b).ravel(),
                                               np.asarray(equality), np.array([1.]))
        except RuntimeError as error:
            if diagnostics is not None:
                diagnostics['lp_validation'] = error.certificate
                diagnostics['lp_validation_rejections'] = diagnostics.get('lp_validation_rejections', 0) + 1
                diagnostics['lp_validation_last_rejected'] = error.certificate.copy()
            if attempt:
                raise
        else:
            break
    if diagnostics is not None:
        diagnostics['lp_validation'] = certificate
    alpha = get_pmgda_DWA_coeff(solution[:-1], jhf, norms, m)
    reference = solution[:-1] @ unit.double().cpu().numpy()
    return _certify_direction(alpha, jac, reference)


def get_pmgda_DWA_coeff(mu, Jhf, G_norm, m):
    """Reconstruct exactly the combination of unit gradient rows used in the LP."""
    jhf = torch.as_tensor(Jhf)
    norms = torch.as_tensor(G_norm, dtype=jhf.dtype, device=jhf.device).reshape(-1)
    weights = torch.as_tensor(mu, dtype=jhf.dtype, device=jhf.device)
    safe = torch.where(norms > 0, norms, torch.ones_like(norms))
    inverse = torch.where(norms > 0, 1 / safe, torch.zeros_like(norms))
    result = weights[:m] * inverse[:m] + weights[m] * inverse[m] * jhf
    if not torch.isfinite(result).all():
        raise RuntimeError('PMGDA correction coefficients overflowed caller dtype')
    return result


def solve_mgda_null(G_tilde):
    # G_tilde.shape: (m+1, n)
    GG = G_tilde @ G_tilde.T
    # GG.shape : (m+1, m+1)
    Q = matrix(GG.astype(np.double))
    m, n = G_tilde.shape
    p = matrix(np.zeros(m))
    G = -np.eye(m)
    G[-1][-1] = 0.0
    G = matrix(G)

    h = matrix(np.zeros(m))
    A = np.ones(m)
    A[-1] = 0
    A = matrix(A, (1, m))
    b = matrix(1.0)
    sol = solvers.qp(Q, p, G, h, A, b)
    res = np.array(sol['x']).squeeze()
    gw = res @ G_tilde
    return gw

def get_Jhf(f_arr, pref, return_h=False):
    f = Variable(f_arr, requires_grad=True)
    h = constraint(f, pref=pref)
    h.backward()
    Jhf = f.grad.detach().clone().cpu().numpy()
    if return_h:
        return Jhf, h.detach().item()
    else:
        return Jhf


class PMGDASolver(GradBaseSolver):
    # The PGMDA paper: http://arxiv.org/abs/2402.09492.
    def __init__(self, problem, prefs, step_size=1e-3, n_epoch=500, tol=1e-3,
                 sigma=None, h_tol=None, folder_name=None, *, record_history=True, hv_ref=None, lp_scaling=DEFAULT_LP_SCALING,
                 update_rule='directional_backtracking', normalize_direction=False):
        if update_rule not in ('directional_backtracking', 'directional_backtracking_v1', 'legacy_adam'):
            raise ValueError('Choose directional_backtracking, directional_backtracking_v1 or legacy_adam')
        self.update_rule = update_rule
        # Optional unit-length directions make step_size a distance before
        # backtracking. Never change the certified coefficients in the core.
        if normalize_direction and update_rule != 'directional_backtracking':
            raise ValueError('normalize_direction requires directional_backtracking')
        self.normalize_direction = normalize_direction
        self.folder_name=folder_name
        self.problem = problem
        self.n_epoch = n_epoch
        self.pmgda_core = PMGDACore(n_var=problem.n_var, prefs=prefs, sigma=sigma, h_tol=h_tol, lp_scaling=lp_scaling)
        self.sigma = self.pmgda_core.sigma
        self.h_tol = self.pmgda_core.h_eps
        self.prefs = prefs
        self.solver_name = 'PMGDA'
        super().__init__(step_size, n_epoch, tol, self.pmgda_core,
                         record_history=record_history, hv_ref=hv_ref)

    def solve(self, x_init):
        if self.update_rule in ('directional_backtracking', 'directional_backtracking_v1'):
            from libmoon.solver.gradient.methods.preference_step import directional_solve
            return directional_solve(self, x_init)
        return super().solve(self.problem, x_init, self.prefs)
