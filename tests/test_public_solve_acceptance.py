"""Public solver integration against independent objectives, LP/QP and Adam.

These are bounded numerical regressions, not performance experiments. No
production core or optimizer is used to construct the expected trajectory.
PMGDA's Adam recurrence is selected explicitly; directional backtracking has
its own public-contract and finite-step acceptance regressions.
"""
from decimal import Decimal, localcontext

import numpy as np
import pytest
import torch
from scipy.optimize import linprog, minimize

from libmoon.solver.gradient.methods.epo_solver import EPOSolver
from libmoon.solver.gradient.methods.mgda_solver import MGDAUBSolver
from libmoon.solver.gradient.methods.pmgda_solver import PMGDASolver


SOLVERS = [EPOSolver, PMGDASolver, MGDAUBSolver]


def adam_solver(solver_cls, *args, **kwargs):
    if solver_cls is PMGDASolver:
        kwargs['update_rule'] = 'legacy_adam'
    return solver_cls(*args, **kwargs)


@pytest.fixture(params=['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def device(request):
    return request.param


class AnalyticProblem:
    problem_name = 'public-solve-regression'

    def __init__(self, m=2, bounded=True):
        self.n_var = self.n_obj = m
        self.inputs = []
        if bounded:
            self.lbound, self.ubound = np.zeros(m), np.ones(m)

    def evaluate(self, x):
        self.inputs.append(x.detach().cpu().numpy().copy())
        scale = torch.arange(1, self.n_obj + 1, dtype=x.dtype, device=x.device)
        return 2 + scale * x.square() + .3 * x.sum(dim=1, keepdim=True)


def values_and_jacobian(x):
    m = x.shape[-1]
    f = 2 + np.arange(1, m + 1) * x**2 + .3 * x.sum()
    j = .3 * np.ones((m, m)) + np.diag(2 * np.arange(1, m + 1) * x)
    return f, j


def reference_gradient(method, f, j, pref, h_tol=.01, sigma=.95, *, certificate=False):
    m, n = j.shape
    if method == 'EPO':
        with localcontext() as ctx:
            ctx.prec = 80
            r = [Decimal.from_float(float(v)) for v in 1 / pref]
            weighted = [Decimal.from_float(float(v)) * w for v, w in zip(f, r)]
            p = [v / sum(weighted) for v in weighted]
            logs = [(m * v).ln() for v in p]
            mu = sum(v * log for v, log in zip(p, logs))
            adjustment = np.array([float(w * (log - mu)) for w, log in zip(r, logs)])
        gram, branch = j @ j.T, 'dom'
        ca = gram @ adjustment
        if float(mu) > 1e-4:
            branch = 'bal'
            active, rhs = np.ones(m, dtype=bool), np.zeros(m)
            if (ca > 0).any():
                active, rhs = ca <= 0, ca.copy()
                maximum = np.array([v == max(weighted) for v in weighted])
                active[maximum], rhs[maximum] = True, 0
            a, b, objective = -gram[active], -rhs[active], -ca
        else:
            a, b, objective = np.vstack([-gram, -ca]), np.r_[np.zeros(m), -min(ca.max(), 0)], -gram.sum(axis=0)
        ref = linprog(objective, A_ub=a, b_ub=b, A_eq=[np.ones(m)], b_eq=[1], bounds=(0, None), method='highs',
                      options={'primal_feasibility_tolerance': 1e-10, 'dual_feasibility_tolerance': 1e-10})
        assert ref.success, ref.message
        if certificate:
            return dict(branch=branch, a=a, b=b, objective=objective, optimum=ref.fun)
        return ref.x @ j, branch
    constraints = [{'type': 'ineq', 'fun': lambda v: v[-1] - j @ v[:-1],
                    'jac': lambda v: np.c_[-j, np.ones(m)]}]
    branch = 'mgda'
    if method == 'PMGDA':
        ray = pref / np.linalg.norm(pref)
        residual = f - (f @ ray) * ray
        h = np.linalg.norm(residual)
        # Differentiating the orthogonal projection is necessary even at a
        # rounded near-zero residual; it is an independent analytic derivative.
        c = (residual / h) @ (np.eye(m) - np.outer(ray, ray)) if h else np.zeros(m)
        g = c @ j
        if h > h_tol:
            rows = np.vstack([j, g])
            norms = np.linalg.norm(rows, axis=1)
            unit = rows / np.where(norms > 0, norms, 1)[:, None]
            a = np.vstack([np.c_[-j @ unit.T, -np.ones(m)], np.r_[-g @ unit.T, 0]])
            ref = linprog(np.r_[np.zeros(m + 1), 1], A_ub=a,
                          b_ub=np.r_[np.zeros(m), -sigma * np.linalg.norm(g)],
                          A_eq=[np.r_[np.ones(m + 1), 0]], b_eq=[1],
                          bounds=[(0, None)] * (m + 1) + [(None, None)], method='highs',
                          options={'primal_feasibility_tolerance': 1e-10, 'dual_feasibility_tolerance': 1e-10})
            assert ref.success, ref.message
            if certificate:
                return dict(branch='correction', unit=unit, gh=g, optimum=ref.fun)
            return ref.x[:-1] @ unit, 'correction'
        branch = 'prediction'
        if np.linalg.norm(g) > 1e-12:
            g = g / np.linalg.norm(g)
            constraints.append({'type': 'eq', 'fun': lambda v: g @ v[:-1],
                                'jac': lambda v: np.r_[g, 0]})
    ref = minimize(lambda v: v[-1] + .5 * (v[:-1] @ v[:-1]), np.zeros(n + 1),
                   jac=lambda v: np.r_[v[:-1], 1], constraints=constraints,
                   method='SLSQP', options={'ftol': 1e-13, 'maxiter': 300})
    assert ref.success, ref.message
    return -ref.x[:-1], branch


def certify_lp_direction(method, f, j, pref, alpha, tolerance):
    """LP optima need not have unique coefficients or gradient directions."""
    data = reference_gradient(method, f, j, pref, certificate=True)
    direction = alpha @ j
    if method == 'EPO':
        assert alpha.min() >= -tolerance and abs(alpha.sum()-1) <= tolerance
        scale = np.maximum(np.max(abs(data['a']), axis=1), abs(data['b']))
        scale = np.where(scale > 0, scale, 1.)
        feasibility = max(0., float(np.max((data['a'] @ alpha-data['b'])/scale)))
        gap = abs(data['objective'] @ alpha-data['optimum']) / max(1., np.max(abs(data['objective'])))
    else:
        unit, gh = data['unit'], data['gh']
        feasibility = max(0., float(.95-gh @ direction/(np.linalg.norm(gh) or 1.)),
                          float(np.linalg.norm(direction)-1.))
        # Certify membership in the original normalized-gradient convex hull,
        # allowing just the declared caller-precision reconstruction tolerance.
        hull = linprog(np.zeros(len(unit)), A_ub=np.vstack([unit.T, -unit.T]),
                       b_ub=np.r_[direction+tolerance, -direction+tolerance],
                       A_eq=[np.ones(len(unit))], b_eq=[1.], bounds=(0, None), method='highs',
                       options={'primal_feasibility_tolerance': 1e-10, 'dual_feasibility_tolerance': 1e-10})
        assert hull.success, hull.message
        gap = abs(np.max(-j @ direction)-data['optimum']) / max(1., np.max(abs(j)), abs(data['optimum']))
    assert feasibility <= tolerance
    assert gap <= tolerance
    return float(feasibility), float(gap)


@pytest.mark.parametrize('solver_cls', SOLVERS)
@pytest.mark.parametrize('m', [2, 3, 5])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('record', [False, True])
def test_public_trajectory_matches_independent_math(solver_cls, m, dtype, record, device):
    x = torch.tensor(np.array([np.linspace(.002, .08, m), np.linspace(.4, .7, m)]), dtype=dtype, device=device)
    before = x.clone()
    prefs = torch.tensor(np.array([np.linspace(.2, .8, m), np.linspace(.8, .2, m)]), dtype=dtype, device=device)
    problem = AnalyticProblem(m)
    solver = adam_solver(solver_cls, problem, prefs, step_size=.035, n_epoch=4, tol=None,
                        record_history=record, hv_ref=np.full(m, 5.))
    result = solver.solve(x)
    current = x.double().cpu().numpy().copy()
    moment, variance = np.zeros_like(current), np.zeros_like(current)
    expected_inputs, expected_y = [], []
    for t in range(1, 5):
        expected_inputs.append(current.copy())
        rows = [values_and_jacobian(row) for row in current]
        expected_y.append(np.array([row[0] for row in rows]))
        grad = np.array([reference_gradient(solver.solver_name, f, j, p)[0]
                         for (f, j), p in zip(rows, prefs.double().cpu().numpy())])
        moment = .9 * moment + .1 * grad
        variance = .999 * variance + .001 * grad**2
        current -= .035 * (moment / (1 - .9**t)) / (np.sqrt(variance / (1 - .999**t)) + 1e-8)
        current = np.clip(current, 1e-5, 1 - 1e-5)
    atol = 3e-6 if dtype == torch.float32 else 2e-8
    np.testing.assert_allclose(problem.inputs[:4], expected_inputs, rtol=atol, atol=atol)
    np.testing.assert_allclose(result['x'], current, rtol=atol, atol=atol)
    np.testing.assert_allclose(result['y'], [values_and_jacobian(row)[0] for row in result['x']], rtol=atol, atol=atol)
    torch.testing.assert_close(x, before, rtol=0, atol=0)
    assert result['n_iter'] == 4 and result['stop_reason'] == 'max_epochs'
    assert result['history_timing'] == 'pre_update'
    if record:
        np.testing.assert_allclose(result['y_history'], expected_y, rtol=atol, atol=atol)
        previous = np.asarray(expected_inputs)
        following = np.concatenate([previous[1:], current[None]], axis=0)
        np.testing.assert_allclose(result['step_norm_history'], np.max(abs(following - previous), axis=(1, 2)), atol=atol)
        assert len(result['hv_history']) == 4
    else:
        assert result['y_history'] == result['hv_history'] == result['step_norm_history'] == []
    # A second public solve must start fresh Adam moments.
    again = solver.solve(before)
    np.testing.assert_array_equal(again['x'], result['x'])


@pytest.mark.parametrize('solver_cls', SOLVERS)
@pytest.mark.parametrize('m', [2, 3, 5])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_public_adam_state_and_projection_match_independent_recurrence(
        solver_cls, m, dtype, device, monkeypatch, request):
    from libmoon.solver.gradient.methods import base_solver

    traces, cores = [], []

    def host(value):
        return value.detach().double().cpu().numpy().copy()

    class ObservedAdam(torch.optim.Adam):
        def step(self, *args, **kwargs):
            parameter = self.param_groups[0]['params'][0]
            assert parameter.device.type == parameter.grad.device.type == device
            assert parameter.dtype == parameter.grad.dtype == dtype
            before, grad = host(parameter), host(parameter.grad)
            outcome = super().step(*args, **kwargs)
            state = self.state[parameter]
            assert state['exp_avg'].device == state['exp_avg_sq'].device == parameter.device
            assert state['exp_avg'].dtype == state['exp_avg_sq'].dtype == dtype
            traces.append(dict(before=before, grad=grad, raw=host(parameter),
                               moment=host(state['exp_avg']), variance=host(state['exp_avg_sq']),
                               step=float(state['step'])))
            return outcome

    monkeypatch.setattr(base_solver, 'Adam', ObservedAdam)
    x = torch.tensor(np.array([np.linspace(.002, .08, m), np.linspace(.4, .7, m)]),
                     dtype=dtype, device=device)
    initial = x.clone()
    prefs = torch.tensor(np.array([np.linspace(.2, .8, m), np.linspace(.8, .2, m)]),
                         dtype=dtype, device=device)
    problem = AnalyticProblem(m)
    solver = adam_solver(solver_cls, problem, prefs, step_size=.035, n_epoch=4, tol=None, hv_ref=[5]*m)
    original = solver.core_solver.get_alpha

    def observe(jacobian, losses, idx):
        assert jacobian.device.type == losses.device.type == device
        assert jacobian.dtype == losses.dtype == dtype
        alpha = original(jacobian, losses, idx)
        assert alpha.device == jacobian.device and alpha.dtype == dtype
        cores.append(dict(j=host(jacobian), f=host(losses), alpha=host(alpha)))
        return alpha

    monkeypatch.setattr(solver.core_solver, 'get_alpha', observe)
    result = solver.solve(x)
    assert len(traces) == 4 and len(cores) == 8
    moment, variance = np.zeros_like(host(x)), np.zeros_like(host(x))
    tolerance = 3e-6 if dtype == torch.float32 else 2e-8
    maxima = dict(jacobian=0., core_direction=0., lp_feasibility=0., lp_optimality=0., composition=0., moment=0.,
                  variance=0., adam_proposal=0., projection=0., final_objectives=0.)

    def check(name, actual, expected, tol=tolerance):
        actual, expected = np.asarray(actual), np.asarray(expected)
        error = np.max(abs(actual-expected)) / max(1., float(np.max(abs(expected))))
        maxima[name] = max(maxima[name], float(error))
        np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)

    projections = 0
    for t, trace in enumerate(traces, 1):
        assert trace['step'] == t
        reference = []
        for idx, row in enumerate(trace['before']):
            f, j = values_and_jacobian(row)
            core = cores[2*(t-1)+idx]
            check('jacobian', core['j'], j)
            np.testing.assert_allclose(core['f'], f, rtol=tolerance, atol=tolerance)
            direction, branch = reference_gradient(solver.solver_name, core['f'], core['j'], host(prefs)[idx])
            if solver.solver_name == 'EPO' or branch == 'correction':
                feasibility, gap = certify_lp_direction(solver.solver_name, core['f'], core['j'],
                                                        host(prefs)[idx], core['alpha'],
                                                        3e-6 if dtype == torch.float32 else 1e-7)
                maxima['lp_feasibility'] = max(maxima['lp_feasibility'], feasibility)
                maxima['lp_optimality'] = max(maxima['lp_optimality'], gap)
            else:
                check('core_direction', core['alpha'] @ core['j'], direction)
            check('composition', trace['grad'][idx], core['alpha'] @ core['j'])
            reference.append(core['alpha'] @ core['j'])
        # Each actual direction is independently certified first. For LPs,
        # a different optimal direction is valid; the update must use precisely
        # the returned direction rather than the oracle's chosen LP vertex.
        check('composition', trace['grad'], reference)
        moment = .9 * moment + .1 * trace['grad']
        variance = .999 * variance + .001 * trace['grad']**2
        check('moment', trace['moment'], moment)
        check('variance', trace['variance'], variance)
        proposal = trace['before'] - .035 * (moment/(1-.9**t)) / (
            np.sqrt(variance/(1-.999**t)) + 1e-8)
        check('adam_proposal', trace['raw'], proposal)
        bounds = np.array([1e-5, 1-1e-5], dtype=np.float32 if dtype == torch.float32 else np.float64)
        projected = np.clip(trace['raw'], *bounds)
        following = traces[t]['before'] if t < 4 else result['x']
        check('projection', following, projected, tol=0.)
        projections += int(np.any(trace['raw'] != projected))
        np.testing.assert_allclose(result['step_norm_history'][t-1],
                                   np.max(abs(following-trace['before'])),
                                   rtol=tolerance, atol=tolerance)
    assert projections > 0
    check('final_objectives', result['y'], [values_and_jacobian(row)[0] for row in result['x']])
    torch.testing.assert_close(x, initial, rtol=0, atol=0)
    assert result['n_iter'] == 4 and result['stop_reason'] == 'max_epochs'
    request.node.user_properties.extend((name, str(value)) for name, value in maxima.items())


@pytest.mark.parametrize('solver_cls', SOLVERS)
def test_preference_batch_mismatch_is_rejected_before_evaluation(solver_cls):
    problem = AnalyticProblem()
    solver = solver_cls(problem, torch.tensor([[.3, .7]]), n_epoch=1, tol=None, hv_ref=[5, 5])
    with pytest.raises(ValueError, match='shape|matching|rows'):
        solver.solve(torch.tensor([[.2, .4], [.6, .8]]))
    assert not problem.inputs


def test_numpy_preference_keeps_float64_pmgda_branch(device):
    class Identity(AnalyticProblem):
        def evaluate(self, x):
            return x
    pref = np.array([[.8123456789, .1876543211]], dtype=np.float64)
    x = torch.tensor([[.8012126781251817, .19514928749927335]], dtype=torch.float64, device=device)
    f = x.cpu().numpy()[0]
    ray = pref[0] / np.linalg.norm(pref[0])
    h = np.linalg.norm(f - (f @ ray) * ray)
    outcomes = []
    for p in (pref, torch.from_numpy(pref.copy())):
        solver = PMGDASolver(Identity(), p, h_tol=h + 1e-10, n_epoch=1, tol=None, hv_ref=[5, 5])
        outcomes.append(solver.solve(x)['x'])
        assert solver.pmgda_core.diagnostics['prediction_steps'] == 1
    np.testing.assert_allclose(*outcomes, rtol=0, atol=1e-12)


@pytest.mark.parametrize('epochs', [0, 1])
def test_epo_final_objectives_must_remain_in_declared_domain(epochs, device):
    class Shifted(AnalyticProblem):
        def evaluate(self, x):
            return x - .5
    solver = EPOSolver(Shifted(), torch.full((1, 2), .5, dtype=torch.float64),
                       step_size=.01, n_epoch=epochs, tol=None, hv_ref=[5, 5])
    x = torch.full((1, 2), .505 if epochs else .495, dtype=torch.float64, device=device)
    with pytest.raises(ValueError, match='positive'):
        solver.solve(x)


@pytest.mark.parametrize('solver_cls', SOLVERS)
@pytest.mark.parametrize('epochs,tol,expected,reason', [(0, None, 0, 'max_epochs'), (3, None, 3, 'max_epochs'), (3, 0, 3, 'max_epochs'), (3, 1e-4, 1, 'step_tolerance')])
def test_stationary_and_zero_budget_public_contract(solver_cls, epochs, tol, expected, reason, device):
    class Stationary(AnalyticProblem):
        def evaluate(self, x):
            return x * 0 + 1
    solver = adam_solver(solver_cls, Stationary(), torch.full((2, 2), .5), n_epoch=epochs, tol=tol, hv_ref=[5, 5])
    x = torch.full((2, 2), .5, device=device)
    result = solver.solve(x)
    np.testing.assert_array_equal(result['x'], x.cpu().numpy())
    np.testing.assert_array_equal(result['y'], np.ones((2, 2)))
    assert result['n_iter'] == expected and result['stop_reason'] == reason
    assert len(result['y_history']) == expected


@pytest.mark.parametrize('solver_cls', SOLVERS)
def test_final_shape_is_validated(solver_cls):
    class WrongFinal(AnalyticProblem):
        def evaluate(self, x):
            value = super().evaluate(x)
            return value if len(self.inputs) == 1 else value[:, :1]
    solver = solver_cls(WrongFinal(), torch.tensor([[.3, .7]]), n_epoch=1, tol=None, hv_ref=[5, 5])
    with pytest.raises(ValueError, match='shape'):
        solver.solve(torch.tensor([[.2, .4]]))


@pytest.mark.parametrize('solver_cls', SOLVERS)
def test_nonfinite_initial_decisions_cannot_be_hidden(solver_cls):
    class HidesNan(AnalyticProblem):
        def evaluate(self, x):
            return torch.nan_to_num(x) * 0 + 1
    solver = solver_cls(HidesNan(), torch.full((1, 2), .5), n_epoch=0, hv_ref=[5, 5])
    with pytest.raises(ValueError, match='finite'):
        solver.solve(torch.tensor([[float('nan'), .4]]))


@pytest.mark.parametrize('solver_cls', SOLVERS)
def test_backend_failure_reaches_public_caller(solver_cls, monkeypatch):
    solver = solver_cls(AnalyticProblem(), torch.tensor([[.3, .7]]), n_epoch=1, hv_ref=[5, 5])
    def fail(*args, **kwargs):
        raise RuntimeError('injected backend certification failure')
    monkeypatch.setattr(solver.core_solver, 'get_alpha', fail)
    x = torch.tensor([[.2, .4]])
    before = x.clone()
    with pytest.raises(RuntimeError, match='certification failure'):
        solver.solve(x)
    torch.testing.assert_close(x, before, rtol=0, atol=0)


@pytest.mark.parametrize('solver_cls', SOLVERS)
def test_small_box_projection_stays_feasible(solver_cls, device):
    problem = AnalyticProblem()
    problem.lbound = np.array([0., .5])
    problem.ubound = problem.lbound + 1e-6
    x = torch.tensor(((problem.lbound + problem.ubound) / 2)[None], dtype=torch.float64, device=device)
    solver = solver_cls(problem, torch.tensor([[.3, .7]], dtype=torch.float64),
                        step_size=.01, n_epoch=1, tol=None, hv_ref=[5, 5])
    result = solver.solve(x)
    assert (result['x'] >= problem.lbound).all()
    assert (result['x'] <= problem.ubound).all()


@pytest.mark.parametrize('pref', [[[0., 0.]], [[-.1, 1.]], [[float('nan'), 1.]]])
def test_pmgda_invalid_preferences_fail_even_without_updates(pref):
    with pytest.raises(ValueError, match='preference'):
        PMGDASolver(AnalyticProblem(), torch.tensor(pref), n_epoch=0, hv_ref=[5, 5]).solve(torch.tensor([[.2, .4]]))


@pytest.mark.parametrize('solver_cls', SOLVERS)
@pytest.mark.parametrize('bad_epoch', [1.5, float('nan'), True])
def test_invalid_update_budget_is_rejected(solver_cls, bad_epoch):
    with pytest.raises(ValueError, match='epoch|integer'):
        solver_cls(AnalyticProblem(), torch.tensor([[.3, .7]]), n_epoch=bad_epoch, hv_ref=[5, 5])


@pytest.mark.parametrize('solver_cls', SOLVERS)
def test_public_gradient_uses_the_same_diagonal_jacobian_as_core(solver_cls, device):
    class Coupled(AnalyticProblem):
        def evaluate(self, x):
            # Other rows have large derivatives, but the per-point cores use
            # the diagonal blocks d f[k] / d x[k].
            return super().evaluate(x) - 4 * x.flip(0)
    x = torch.tensor([[.2, .3], [.4, .5]], dtype=torch.float64, device=device)
    prefs = torch.tensor([[.3, .7], [.8, .2]], dtype=torch.float64, device=device)
    problem = Coupled()
    f = problem.evaluate(x).cpu().numpy()
    grad = np.array([reference_gradient(solver_cls(AnalyticProblem(), prefs).solver_name,
                                       f[k], values_and_jacobian(row)[1], prefs[k].cpu().numpy())[0]
                     for k, row in enumerate(x.cpu().numpy())])
    expected = x.cpu().numpy() - .01 * grad / (np.abs(grad) + 1e-8)
    solver = adam_solver(solver_cls, problem, prefs, step_size=.01, n_epoch=1, tol=None, hv_ref=[5, 5])
    np.testing.assert_allclose(solver.solve(x)['x'], expected, atol=1e-8, rtol=0)


@pytest.mark.parametrize('m', [2, 3, 5])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_pmgda_prediction_public_update_matches_primal(m, dtype, device):
    x = torch.tensor(np.linspace(.35, .6, m)[None], dtype=dtype, device=device)
    f, j = values_and_jacobian(x.double().cpu().numpy()[0])
    pref = (f + np.resize([.001, -.002], m)).astype(np.float32 if dtype == torch.float32 else np.float64)
    grad, branch = reference_gradient('PMGDA', f, j, pref)
    assert branch == 'prediction'
    solver = PMGDASolver(AnalyticProblem(m), torch.tensor(pref[None], device=device),
                         step_size=.002, n_epoch=1, tol=None, hv_ref=[5]*m, update_rule='legacy_adam')
    actual = solver.solve(x)
    expected = x.double().cpu().numpy() - .002 * grad / (abs(grad) + 1e-8)
    np.testing.assert_allclose(actual['x'], expected, rtol=0, atol=3e-6 if dtype == torch.float32 else 1e-9)
    assert solver.pmgda_core.diagnostics['prediction_steps'] == 1


@pytest.mark.parametrize('m', [2, 3, 5])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_epo_dominance_public_update_matches_independent_lp(m, dtype, device):
    x = torch.tensor(np.linspace(.35, .6, m)[None], dtype=dtype, device=device)
    f, j = values_and_jacobian(x.double().cpu().numpy()[0])
    pref = f.astype(np.float32 if dtype == torch.float32 else np.float64)
    grad, branch = reference_gradient('EPO', f, j, pref)
    assert branch == 'dom'
    solver = EPOSolver(AnalyticProblem(m), torch.tensor(pref[None], device=device),
                       step_size=.002, n_epoch=1, tol=None, hv_ref=[5]*m)
    actual = solver.solve(x)
    expected = x.double().cpu().numpy() - .002 * grad / (abs(grad) + 1e-8)
    np.testing.assert_allclose(actual['x'], expected, rtol=0, atol=3e-6 if dtype == torch.float32 else 1e-9)
    assert solver.epo_core.epo_lp_arr[0].last_move == 'dom'


@pytest.mark.parametrize('solver_cls', SOLVERS)
def test_stop_requires_all_points_and_unbounded_problem_is_supported(solver_cls, device):
    class Squared(AnalyticProblem):
        def evaluate(self, x):
            return x.square() + 1
    solver = solver_cls(Squared(bounded=False), torch.full((2, 2), .5),
                        n_epoch=2, step_size=.01, tol=1e-5, hv_ref=[5, 5])
    x = torch.tensor([[0., 0.], [.4, .4]], device=device)
    result = solver.solve(x)
    assert result['n_iter'] == 2 and result['stop_reason'] == 'max_epochs'
    np.testing.assert_array_equal(result['x'][0], [0., 0.])
    assert (result['x'][1] < .4).all()
