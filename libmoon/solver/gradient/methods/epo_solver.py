"""EPO with strictly positive objective/preference contracts and checked LP status.

Reference: dbmptr/EPOSearch, multiMNIST/epo_lp.py. LibMOON preferences are target
rays, so the EPO importance weights are their reciprocals.
Upstream copyright (c) 2020 Debabrata Mahapatra; MIT notice is preserved in
libmoon/third_party/EPOSearch-LICENSE.txt.
"""
from copy import deepcopy
from decimal import Decimal, localcontext
from math import ceil, fsum
from numbers import Integral

import numpy as np
from libmoon._optional import cp
import torch
from libmoon.solver.gradient.methods.base_solver import GradBaseSolver
from libmoon.solver.gradient.methods.core.lp_validation import validate_lp_solution, scale_lp, DEFAULT_LP_SCALING


def _positive_vector(value, name):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 1 or len(value) < 2 or not np.isfinite(value).all() or (value <= 0).any():
        raise ValueError(f'{name} must be a finite, strictly positive vector with >=2 entries')
    return value


def mu(rl, normed=False):
    values = np.asarray(rl, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or (values < 0).any() or values.max() <= 0:
        raise ValueError('Weighted losses must be finite, nonnegative and have positive mass')
    if normed:
        if not np.isclose(values.sum(), 1.):
            raise ValueError('Normalized weights must sum to one')
        p = values
    else:
        scaled = values / values.max()
        p = scaled / scaled.sum()
    nonzero = p > 0
    return float(np.sum(p[nonzero] * np.log(len(p) * p[nonzero])))


def _precise_centered_adjustments(losses, weights):
    """Evaluate the same centered log expression when float64 loses balance."""
    with localcontext() as context:
        context.prec = 80
        products = [Decimal.from_float(float(loss)) * Decimal.from_float(float(weight))
                    for loss, weight in zip(losses, weights)]
        largest = max(products)
        scaled = [value / largest for value in products]
        total = sum(scaled)
        relative_logs = [value.ln() for value in scaled]
        mean_log = sum(value * log for value, log in zip(scaled, relative_logs)) / total
        gap = float((Decimal(len(scaled)) / total).ln() + mean_log)
        adjustment = np.array([
            float(Decimal.from_float(float(weight)) * (log - mean_log))
            for weight, log in zip(weights, relative_logs)
        ])
    return gap, adjustment


def adjustments(l, r=1):
    losses = _positive_vector(l, 'EPO objectives')
    if isinstance(r, torch.Tensor):
        r = r.detach().cpu().numpy()
    weights = _positive_vector(np.broadcast_to(r, losses.shape), 'EPO importance weights')
    with np.errstate(over='ignore', under='ignore'):
        rl = losses * weights
    if not np.isfinite(rl).all():
        raise ValueError('EPO weighted objectives/adjustments must be finite; rescale inputs')
    loss_logs, weight_logs = np.log(losses), np.log(weights)
    logs = loss_logs + weight_logs
    # a_i/r_i = log(q_i) - sum_j p_j*log(q_j), q_i=(r_i*l_i)/max_j(r_j*l_j).
    # Cancel the common log(m/sum(q)) symbolically, before floating-point work.
    # The precision window selects arithmetic, not an EPO branch or a zero cutoff.
    # Entropy is second order near uniformity; its normalization and mean terms
    # are first order. Use more precision before their cancellation is material.
    precision_window = np.finfo(np.float64).eps ** .25 * max(
        1., np.max(np.abs(loss_logs)), np.max(np.abs(weight_logs)))
    if np.ptp(logs) <= precision_window:
        gap, a = _precise_centered_adjustments(losses, weights)
    else:
        if (rl >= np.finfo(np.float64).tiny).all():
            scaled = rl / rl.max()
            relative_logs = logs - np.log(rl.max())
            nonzero = scaled > 0
            relative_logs[nonzero] = np.log(scaled[nonzero])
        else:
            relative_logs = logs - logs.max()
            scaled = np.exp(relative_logs)
        total = fsum(scaled)
        mean_log = fsum(scaled * relative_logs) / total
        gap = float(np.log(len(scaled) / total) + mean_log)
        a = weights * (relative_logs - mean_log)
    if not np.isfinite(a).all():
        raise ValueError('EPO weighted objectives/adjustments must be finite; rescale inputs')
    return rl, gap, a


def _precise_epo_data(losses, weights, gradients, gram_input):
    """Evaluate the original Gram/adjustment product before intermediate rounding."""
    weighted_logs = np.log10(losses) + np.log10(weights)
    nonzero = np.abs(gradients[gradients != 0])
    gradient_span = np.ptp(np.log10(nonzero)) if len(nonzero) else 0.
    digits = max(80, ceil(np.ptp(weighted_logs)) + 80,
                 ceil(gradient_span * (1 if gram_input else 2)) + 80)
    with localcontext() as context:
        context.prec = digits
        r = [Decimal.from_float(float(v)) for v in weights]
        weighted = [Decimal.from_float(float(v)) * w for v, w in zip(losses, r)]
        q = [v / max(weighted) for v in weighted]
        logs = [v.ln() for v in q]
        total = sum(q)
        mean = sum(v * log for v, log in zip(q, logs)) / total
        gap = (Decimal(len(q)) / total).ln() + mean
        adjustment = [w * (log - mean) for w, log in zip(r, logs)]
        j = [[Decimal.from_float(float(v)) for v in row] for row in gradients]
        gram = j if gram_input else [[sum(x * y for x, y in zip(row, other))
                                     for other in j] for row in j]
        ca = [sum(v * a for v, a in zip(row, adjustment)) for row in gram]
    return dict(digits=digits, weighted=weighted, gap=gap, gram=gram, ca=ca)


def _scale_precise_lp(costs, rows, bounds, digits):
    """Positive scaling of original Decimal coefficients before float conversion."""
    def convert(values, scale):
        scaled = np.array([float(v / scale) for v in values])
        if any(v != 0 and f == 0 for v, f in zip(values, scaled)):
            raw = np.array([float(v) for v in values])
            if not np.isfinite(raw).all() or any(v != 0 and f == 0 for v, f in zip(values, raw)):
                raise ValueError('EPO LP coefficients cannot preserve nonzero values in float64; rescale inputs')
            return raw
        return scaled

    with localcontext() as context:
        context.prec = digits
        cc = convert(costs, max(abs(v) for v in costs) or Decimal(1))
        aa, bb = [], []
        for row, bound in zip(rows, bounds):
            values = row + [bound]
            converted = convert(values, max(abs(v) for v in values) or Decimal(1))
            aa.append(converted[:-1])
            bb.append(converted[-1])
    return cc, np.array(aa), np.array(bb)


class EPOSolveError(RuntimeError):
    """Unsuccessful EPO solve with a snapshot of the failed linear program.

    The default report contains only status and branch information. Include
    the LP explicitly for local diagnosis. No input tensors are retained.
    """

    @classmethod
    def from_solver(cls, message, *, solver, relaxed):
        # Preserve RuntimeError's args for transport through worker processes.
        error = cls(message)
        error.status = solver.last_status
        error.move = solver.last_move
        error.mu = float(solver.mu_rl)
        error.threshold = float(solver.eps)
        error.relaxed = bool(relaxed and error.move == 'dom')
        error.scaled = bool(solver.lp_scaling)
        error.lp_time_limit_ms = solver.lp_time_limit_ms
        error._program = {name: value.tolist() for name, value in solver.last_lp_data.items()}
        return error

    def to_dict(self, *, include_lp=False):
        """Return JSON-compatible diagnostics independent of subsequent solves."""
        report = dict(status=self.status, move=self.move, mu=self.mu,
                      threshold=self.threshold, relaxed=self.relaxed, scaled=self.scaled,
                      lp_time_limit_ms=self.lp_time_limit_ms)
        if include_lp:
            report['program'] = deepcopy(self._program)
        return report


class EPO_LP:
    def __init__(self, m, n, r, eps=1e-4, *, lp_scaling=DEFAULT_LP_SCALING, lp_time_limit_ms=None):
        self.m, self.n = m, n
        self.r = _positive_vector(r, 'EPO importance weights')
        if self.r.shape != (m,) or not np.isfinite(eps) or eps < 0:
            raise ValueError('Invalid EPO dimensions or tolerance')
        self.eps = eps
        if lp_time_limit_ms is not None and (
                isinstance(lp_time_limit_ms, bool) or not isinstance(lp_time_limit_ms, Integral)
                or not 1 <= lp_time_limit_ms <= 2147483647):
            raise ValueError('lp_time_limit_ms must be None or an integer in [1, 2147483647]')
        self.lp_time_limit_ms = None if lp_time_limit_ms is None else int(lp_time_limit_ms)
        self.lp_scaling = lp_scaling
        self.last_move = None
        self.last_status = None
        self.last_certificate = None
        self.last_construction_precision = {'arithmetic': 'binary', 'digits': 53}
        self.last_lp_data = None
        self.fallback_count = 0  # Strict policy: failures are surfaced, never substituted.
        self.failure_count = 0
        self.alpha = cp.Variable(m)
        self.C = cp.Parameter((m,m))
        self.Ca = cp.Parameter(m)
        self.masked_C = cp.Parameter((m,m))
        self.dom_rhs = cp.Parameter()
        self.rhs = cp.Parameter(m)
        simplex = [self.alpha >= 0, cp.sum(self.alpha) == 1]
        # A zero mask removes a constraint without passing infinity to CVXPY.
        self.prob_bal = cp.Problem(cp.Maximize(self.alpha @ self.Ca), simplex + [
            self.masked_C @ self.alpha >= self.rhs])
        self.prob_dom = cp.Problem(cp.Maximize(cp.sum(self.C @ self.alpha)), simplex + [
            self.C @ self.alpha >= 0, self.alpha @ self.Ca >= self.dom_rhs])
        self.prob_rel = cp.Problem(cp.Maximize(cp.sum(self.C @ self.alpha)), simplex + [self.C @ self.alpha >= 0])
        self.gamma, self.mu_rl = 0., 0.

    def get_alpha(self, l, G, r=None, C=False, relax=False):
        losses = _positive_vector(l, 'EPO objectives')
        weights = self.r if r is None else _positive_vector(r, 'EPO importance weights')
        gradients = np.asarray(G, dtype=np.float64)
        if losses.shape != (self.m,) or weights.shape != (self.m,) or gradients.ndim != 2 or gradients.shape[0] != self.m:
            raise ValueError('EPO objective/gradient/preference dimensions do not match')
        if not np.isfinite(gradients).all() or (C and gradients.shape != (self.m,self.m)):
            raise ValueError('EPO gradients/Gram matrix must have finite matching dimensions')
        gram = gradients if C else gradients @ gradients.T
        if not np.isfinite(gram).all() or not np.allclose(gram, gram.T):
            raise ValueError('EPO Gram matrix must be finite and symmetric')
        if C and np.linalg.eigvalsh(gram).min() < -1e-7 * max(1., np.linalg.norm(gram)):
            raise ValueError('EPO Gram matrix must be positive semidefinite')
        rl, self.mu_rl, adjustment = adjustments(losses, weights)
        ca = gram @ adjustment
        # Cancellation can amplify rounding of Gram or adjustment into a sign
        # change in Ca. Select higher arithmetic precision for the same formula,
        # independently of the LP branch, solver tolerance or optimizer settings.
        absolute_terms = np.abs(gram) @ np.abs(adjustment)
        cancellation = ((absolute_terms > 0) &
                        (np.abs(ca) <= np.sqrt(np.finfo(float).eps) * absolute_terms)).any()
        if not C:
            gram_terms = np.abs(gradients) @ np.abs(gradients).T
            cancellation = cancellation or ((gram_terms > 0) &
                (np.abs(gram) <= np.sqrt(np.finfo(float).eps) * gram_terms)).any()
        gram_underflow = not C and (((gradients != 0).any(axis=1)) & (np.diag(gram) == 0)).any()
        precise = _precise_epo_data(losses, weights, gradients, C) if cancellation or gram_underflow else None
        self.last_construction_precision = dict(arithmetic='decimal', digits=precise['digits']) if precise else dict(arithmetic='binary', digits=53)
        if precise:
            gram = np.array([[float(v) for v in row] for row in precise['gram']])
            ca = np.array([float(v) for v in precise['ca']])
            self.mu_rl = float(precise['gap'])
        self.C.value = gram
        self.Ca.value = ca
        self.dom_rhs.value = min(float(ca.max()), 0.)
        if self.mu_rl > self.eps:
            mask, rhs = np.ones(self.m), np.zeros(self.m)
            positive = np.array([v > 0 for v in precise['ca']]) if precise else ca > 0
            if positive.any():
                mask[positive] = 0
                rhs = ca.copy()
                rhs[positive] = 0
                # Use logs for maximum-weighted-loss comparison even at tiny scale.
                logs = np.log(losses) + np.log(weights)
                largest = np.array([v == max(precise['weighted']) for v in precise['weighted']]) if precise else logs == logs.max()
                mask[largest], rhs[largest] = 1, 0
            self.masked_C.value, self.rhs.value = mask[:, None] * gram, rhs
            problem, self.last_move = self.prob_bal, 'bal'
        else:
            problem, self.last_move = (self.prob_rel if relax else self.prob_dom), 'dom'
        rows, bounds = [-np.eye(self.m)], [np.zeros(self.m)]
        if self.last_move == 'bal':
            rows.append(-self.masked_C.value)
            bounds.append(-self.rhs.value)
            objective = -ca
        else:
            rows.append(-gram)
            bounds.append(np.zeros(self.m))
            objective = -gram.sum(axis=0)
            if not relax:
                rows.append(-ca[None, :])
                bounds.append(np.array([-self.dom_rhs.value]))
        original_a, original_b = np.vstack(rows), np.concatenate(bounds)
        if self.lp_scaling:
            if precise:
                with localcontext() as context:
                    context.prec = precise['digits']
                    pg, pc = precise['gram'], precise['ca']
                    prows = [[Decimal(-int(i == k)) for k in range(self.m)] for i in range(self.m)]
                    pbounds = [Decimal(0)] * self.m
                    if self.last_move == 'bal':
                        prows += [[-v if mask[i] else Decimal(0) for v in row] for i, row in enumerate(pg)]
                        pbounds += [-pc[i] if positive.any() and mask[i] and not largest[i] else Decimal(0) for i in range(self.m)]
                        pcost = [-v for v in pc]
                    else:
                        prows += [[-v for v in row] for row in pg]
                        pbounds += [Decimal(0)] * self.m
                        pcost = [-sum(pg[i][k] for i in range(self.m)) for k in range(self.m)]
                        if not relax:
                            prows.append([-v for v in pc])
                            pbounds.append(-min(max(pc), Decimal(0)))
                cc, aa, bb = _scale_precise_lp(pcost, prows, pbounds, precise['digits'])
                ee, tt = np.ones((1, self.m)), np.array([1.])
            else:
                cc, aa, bb, ee, tt = scale_lp(objective, original_a, original_b,
                                             np.ones((1,self.m)),np.array([1.]))
            problem = cp.Problem(cp.Minimize(cc @ self.alpha),
                                 [aa @ self.alpha <= bb, ee @ self.alpha == tt])
        self.last_lp_data = dict(
            objective=(cc if self.lp_scaling else objective).copy(),
            inequalities=(aa if self.lp_scaling else original_a).copy(),
            bounds=(bb if self.lp_scaling else original_b).copy(),
            equality=np.ones((1, self.m)), target=np.array([1.]))
        self.last_status = None
        self.last_certificate = None
        # Default GLPK tolerances can accept slightly infeasible dominance
        # weights near a rank-deficient Gram matrix and an apparent objective
        # beyond the true feasible optimum. Solve the identical LP more tightly;
        # retain the original post-solve certificate and failure rules.
        # Dual simplex also avoids false infeasible statuses observed with
        # tight tolerances in primal simplex at nearly stationary saved states.
        glpk_options = {'tol_bnd': 1e-9, 'tol_dj': 1e-9, 'meth': 'GLP_DUAL'}
        if self.lp_time_limit_ms is not None:
            glpk_options['tm_lim'] = self.lp_time_limit_ms
        options = {'glpk': glpk_options}
        try:
            self.gamma = problem.solve(solver=cp.GLPK, verbose=False, **options)
        except cp.error.SolverError as error:
            self.failure_count += 1
            self.last_status = 'solver_error'
            detail = '' if self.lp_time_limit_ms is None else (
                f' (GLPK limit {self.lp_time_limit_ms} ms; backend did not certify an optimum)')
            raise EPOSolveError.from_solver(
                'EPO LP solver failed' + detail + '; no fallback algorithm was used',
                solver=self, relaxed=relax) from error
        self.last_status = problem.status
        if problem.status != cp.OPTIMAL or self.alpha.value is None:
            self.failure_count += 1
            raise EPOSolveError.from_solver(
                f'EPO LP failed with status {problem.status}; no fallback algorithm was used',
                solver=self, relaxed=relax)
        alpha = np.asarray(self.alpha.value).reshape(-1)
        if not np.isfinite(alpha).all() or alpha.min() < -1e-7 or abs(alpha.sum()-1) > 1e-7:
            raise RuntimeError('EPO LP returned invalid simplex weights')
        try:
            self.last_certificate = validate_lp_solution(alpha, self.m,
                aa if precise and self.lp_scaling else original_a,
                bb if precise and self.lp_scaling else original_b,
                np.ones((1, self.m)), np.array([1.]))
        except RuntimeError as error:
            self.failure_count += 1
            self.last_certificate = error.certificate
            raise
        if self.lp_scaling:
            self.gamma = float(-objective @ alpha)  # Preserve original maximization units.
            if precise:
                with localcontext() as context:
                    context.prec = precise['digits']
                    self.gamma = float(-sum(v * Decimal.from_float(float(x)) for v, x in zip(pcost, alpha)))
        return alpha.copy()


def solve_epo(grad_arr, losses, pref, epo_lp):
    gradients = grad_arr.detach().cpu().double().numpy()
    losses = losses.detach().cpu().numpy() if isinstance(losses, torch.Tensor) else losses
    # pref remains accepted for backward compatibility; epo_lp owns the reciprocal ray.
    alpha = epo_lp.get_alpha(losses, G=gradients)
    coeff = torch.as_tensor(alpha, dtype=grad_arr.dtype, device=grad_arr.device)
    return coeff @ grad_arr.detach(), alpha

class EPOSolver(GradBaseSolver):
    def __init__(self, problem, prefs, step_size=1e-3, n_epoch=500, tol=None, folder_name=None,
                 *, record_history=True, hv_ref=None, lp_scaling=DEFAULT_LP_SCALING, lp_time_limit_ms=None):
        self.folder_name = folder_name
        self.solver_name = 'EPO'
        self.problem = problem
        self.prefs = prefs
        self.epo_core = EPOCore(n_var=problem.n_var, prefs=prefs, lp_scaling=lp_scaling,
                                lp_time_limit_ms=lp_time_limit_ms)
        super().__init__(step_size, n_epoch, tol, self.epo_core,
                         record_history=record_history, hv_ref=hv_ref)

    def solve(self, x_init):
        return super().solve(self.problem, x_init, self.prefs)


class EPOCore():
    def __init__(self, n_var, prefs, *, lp_scaling=DEFAULT_LP_SCALING, lp_time_limit_ms=None):
        '''
            Input:
            n_var: int, number of variables.
            prefs: (n_prob, n_obj).
        '''
        self.core_name = 'EPOCore'
        self.prefs = prefs
        self.n_var = n_var
        prefs_np = prefs.detach().cpu().numpy() if isinstance(prefs, torch.Tensor) else np.asarray(prefs)
        if (prefs_np.ndim != 2 or prefs_np.shape[0] == 0 or prefs_np.shape[1] < 2
                or not np.isfinite(prefs_np).all() or (prefs_np <= 0).any()):
            raise ValueError('EPO preferences must be finite and strictly positive')
        self.n_prob, self.n_obj = prefs_np.shape
        self.epo_lp_arr = [EPO_LP(m=self.n_obj, n = self.n_var, r=1/pref, lp_scaling=lp_scaling,
                                   lp_time_limit_ms=lp_time_limit_ms) for pref in prefs_np]

    def get_alpha(self, Jacobian, losses, idx):
        _, alpha = solve_epo(Jacobian, losses, self.prefs[idx], self.epo_lp_arr[idx])
        return torch.as_tensor(alpha, dtype=Jacobian.dtype, device=Jacobian.device)
