"""Saved failures checked against independent decision-space optimizations."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from cvxopt import matrix
from scipy.optimize import linprog, minimize

from libmoon.solver.gradient.methods import pmgda_solver as pm

FIXTURES = Path(__file__).parent / 'fixtures' / 'pmgda_numerics_20261005'
FOLLOWUP = Path(__file__).parent / 'fixtures' / 'pmgda_numerics_20261008'
PREDICTION = ([FIXTURES / f'dtlz2-m5-s{seed}.npz' for seed in (415, 418, 419)]
              + [FOLLOWUP / f'evaluation-dtlz2-m5-lr0.003-s{seed}.npz' for seed in (411, 415)])
CORRECTION = ([FIXTURES / 'dtlz4-m5-s412.npz']
              + [FOLLOWUP / f'development-dtlz4-m5-lr0.01-s{seed}.npz' for seed in (311, 312)])


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


@pytest.fixture(params=['cpu', 'cuda'])
def device(request):
    if request.param == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    return request.param


def primal_prediction(j, c):
    # Solve in decision space, without the implementation's projected Gram QP.
    n = j.shape[1]
    g = c @ j
    constraints = [
        {'type': 'ineq', 'fun': lambda v: v[-1] - j @ v[:-1],
         'jac': lambda v: np.c_[-j, np.ones(len(j))]},
        {'type': 'eq', 'fun': lambda v: g @ v[:-1],
         'jac': lambda v: np.r_[g, 0.]},
    ]
    result = minimize(lambda v: v[-1] + .5 * (v[:-1] @ v[:-1]), np.zeros(n + 1),
                      jac=lambda v: np.r_[v[:-1], 1.], constraints=constraints,
                      method='SLSQP', options={'ftol': 1e-12, 'maxiter': 1000})
    assert result.success, result.message
    return result.x[:-1]


@pytest.mark.parametrize('folder', [FIXTURES, FOLLOWUP], ids=lambda p: p.name)
def test_saved_input_provenance(folder):
    manifest = json.loads((folder / 'provenance.json').read_text(encoding='utf-8'))
    assert len(manifest['cases']) == 4
    for case in manifest['cases']:
        assert hashlib.sha256((folder / case['file']).read_bytes()).hexdigest() == case['sha256']


@pytest.mark.parametrize('path', PREDICTION, ids=lambda p: p.stem)
def test_saved_tangent_qp_matches_independent_primal(path, device):
    data = load(path)
    j, c = data['jacobian'], data['constraint_derivative']
    jt = torch.tensor(j, dtype=torch.float64, device=device)
    alpha = pm.solve_pmgda(jt, c, data['h_value'], .01, .95)
    direction = (-alpha @ jt).cpu().numpy()
    expected = primal_prediction(j, c)
    np.testing.assert_allclose(direction, expected, atol=2e-6, rtol=1e-5)
    assert abs((c @ j) @ direction) < 1e-8
    assert np.max(j @ direction) <= 1e-7
    # Exercise the real core, including the preference constraint derivative.
    prefs = torch.tensor(data['preference'][None], dtype=torch.float64, device=device)
    core = pm.PMGDACore(j.shape[1], prefs, sigma=.95, h_tol=.01)
    actual = core.get_alpha(jt, torch.tensor(data['losses'], dtype=torch.float64, device=device), 0)
    np.testing.assert_allclose((-actual @ jt).cpu().numpy(), expected, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize('path', CORRECTION, ids=lambda p: p.stem)
def test_saved_correction_matches_independent_lp(path, device):
    data = load(path)
    j, c = data['jacobian'], data['constraint_derivative']
    jt = torch.tensor(j, dtype=torch.float64, device=device)
    diagnostics = {'lp_calls': 0, 'lp_failures': 0, 'lp_nonoptimal': 0, 'prediction_steps': 0}
    alpha = pm.solve_pmgda(jt, c, data['h_value'], .01, .95, diagnostics)
    direction = (-alpha @ jt).cpu().numpy()
    assert np.isfinite(direction).all()
    g = c @ j
    gradients = np.vstack([j, g])
    norms = np.linalg.norm(gradients, axis=1)
    unit = gradients / np.where(norms > 0, norms, 1.)[:, None]
    # Form the primal direction inequalities rather than using scale_lp.
    a = np.vstack([np.c_[-j @ unit.T, -np.ones(len(j))], np.r_[-g @ unit.T, 0.]])
    b = np.r_[np.zeros(len(j)), -.95 * np.linalg.norm(g)]
    objective = np.r_[np.zeros(len(j) + 1), 1.]
    reference = linprog(objective, A_ub=a, b_ub=b,
                        A_eq=[np.r_[np.ones(len(j) + 1), 0.]], b_eq=[1.],
                        bounds=[(0, None)] * (len(j) + 1) + [(None, None)], method='highs')
    assert reference.success, reference.message
    assert g @ direction <= -.95 * np.linalg.norm(g) + 1e-7
    assert np.linalg.norm(direction) <= 1 + 1e-7
    np.testing.assert_allclose(np.max(j @ direction), reference.fun, atol=1e-8, rtol=1e-6)
    assert diagnostics['lp_validation']['tolerance'] == 1e-7
    assert diagnostics['lp_validation']['inequality_scaled_residual'] <= 1e-7
    assert diagnostics['lp_validation']['equality_scaled_residual'] <= 1e-7
    prefs = torch.tensor(data['preference'][None], dtype=torch.float64, device=device)
    core = pm.PMGDACore(j.shape[1], prefs, sigma=.95, h_tol=.01)
    assert torch.isfinite(core.get_alpha(jt, torch.tensor(data['losses'], dtype=torch.float64, device=device), 0)).all()


@pytest.mark.parametrize('m', [3, 5, 12])
def test_qp_start_satisfies_primal_and_dual_feasibility(monkeypatch, m):
    original = pm.solvers.qp
    captured = []

    def checked_qp(p, q, g, h, a, b, **kwargs):
        start = kwargs['initvals']
        x, s, y, z = [np.asarray(start[k]).ravel() for k in ('x', 's', 'y', 'z')]
        assert (s > 0).all() and (z > 0).all()
        np.testing.assert_allclose(np.asarray(g) @ x + s, np.asarray(h).ravel(), atol=1e-12)
        np.testing.assert_allclose(np.asarray(a) @ x, np.asarray(b).ravel(), atol=1e-12)
        np.testing.assert_allclose(np.asarray(p) @ x + np.asarray(q).ravel()
                                   + np.asarray(g).T @ z + np.asarray(a).T @ y,
                                   np.zeros(len(x)), atol=1e-12)
        result = original(p, q, g, h, a, b, **kwargs)
        captured.append(result['status'])
        return result

    monkeypatch.setattr(pm.solvers, 'qp', checked_qp)
    rng = np.random.default_rng(2105 + m)
    j = rng.normal(size=(m, 7))
    c = rng.normal(size=m)
    actual = pm.prediction_coefficients(torch.tensor(j, dtype=torch.float64), c)
    np.testing.assert_allclose((-actual @ torch.tensor(j)).numpy(), primal_prediction(j, c),
                               atol=1e-5, rtol=1e-5)
    assert captured == ['optimal']


def test_tangent_unknown_is_still_rejected(monkeypatch):
    data = load(PREDICTION[0])
    monkeypatch.setattr(pm.solvers, 'qp', lambda *a, **k: {'status': 'unknown', 'x': matrix(np.full(5, .2))})
    with pytest.raises(RuntimeError, match='tangent QP failed: unknown'):
        pm.prediction_coefficients(torch.tensor(data['jacobian']), data['constraint_derivative'])


def test_tangent_false_optimal_is_still_rejected(monkeypatch):
    data = load(PREDICTION[0])
    monkeypatch.setattr(pm.solvers, 'qp', lambda *a, **k: {'status': 'optimal', 'x': matrix(np.ones(5))})
    with pytest.raises(RuntimeError, match='simplex/optimality certificate'):
        pm.prediction_coefficients(torch.tensor(data['jacobian']), data['constraint_derivative'])


def test_unknown_qp_has_one_bounded_restart_with_identical_problem(monkeypatch):
    original = pm.solvers.qp
    captured = []

    def fail_first(*args, **kwargs):
        captured.append((tuple(np.asarray(v).copy() for v in args), kwargs))
        if len(captured) == 1:
            return {'status': 'unknown', 'x': matrix(np.full(5, .2))}
        return original(*args, **kwargs)

    monkeypatch.setattr(pm.solvers, 'qp', fail_first)
    data = load(PREDICTION[-1])
    diagnostics = {}
    j, c = data['jacobian'], data['constraint_derivative']
    alpha = pm.prediction_coefficients(torch.tensor(j), c, diagnostics=diagnostics)
    np.testing.assert_allclose((-alpha @ torch.tensor(j)).numpy(), primal_prediction(j, c),
                               atol=2e-6, rtol=1e-5)
    assert len(captured) == 2
    assert 'initvals' in captured[0][1] and 'initvals' not in captured[1][1]
    assert captured[0][1]['options'] == captured[1][1]['options']
    assert captured[0][1]['options']['maxiters'] == 200
    for first, second in zip(captured[0][0], captured[1][0]):
        np.testing.assert_array_equal(first, second)
    assert diagnostics == {'qp_calls': 2, 'qp_nonoptimal': 1, 'qp_restarts': 1}


def test_two_unknown_qps_are_rejected_and_counted(monkeypatch):
    monkeypatch.setattr(pm.solvers, 'qp', lambda *a, **k: {'status': 'unknown', 'x': None})
    data = load(PREDICTION[-1])
    diagnostics = {}
    with pytest.raises(RuntimeError, match='tangent QP failed: unknown'):
        pm.prediction_coefficients(torch.tensor(data['jacobian']), data['constraint_derivative'],
                                   diagnostics=diagnostics)
    assert diagnostics == {'qp_calls': 2, 'qp_nonoptimal': 2, 'qp_restarts': 1}


def test_correction_rejects_recorded_false_optimal_and_uses_local_options(monkeypatch):
    data = load(CORRECTION[-1])
    original_options = dict(pm.solvers.options)
    methods = []

    def invalid_lp(*args, **kwargs):
        method = kwargs['options']['glpk']['meth']
        methods.append(method)
        assert kwargs == {'solver': 'glpk', 'options': {'glpk': {
            'msg_lev': 'GLP_MSG_OFF', 'meth': method, 'tol_bnd': 1e-9, 'tol_dj': 1e-9}}}
        return {'status': 'optimal', 'x': matrix(data['backend_solution'])}

    monkeypatch.setattr(pm.solvers, 'lp', invalid_lp)
    with pytest.raises(RuntimeError, match='equality constraint violation'):
        pm.solve_pmgda(torch.tensor(data['jacobian']), data['constraint_derivative'],
                      data['h_value'], .01, .95)
    assert methods == ['GLP_DUAL', 'GLP_PRIMAL']
    assert pm.solvers.options == original_options
