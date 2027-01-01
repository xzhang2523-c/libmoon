"""Numerical and recovery contracts for opt-in precise Matérn GP fitting."""

import json

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from libmoon.solver.mobo.surrogate_models.gaussian_process import GaussianProcess
from libmoon.solver.mobo.surrogate_models import precise_gp
from libmoon.solver.mobo.unified_workflow import run_mobo, resume_mobo


@pytest.mark.parametrize('likelihood', [precise_gp._ExtendedLikelihood, precise_gp._DecimalLikelihood])
def test_precise_likelihood_and_gradient_match_sklearn(likelihood):
    rng = np.random.RandomState(210)
    x = rng.uniform(size=(12, 3))
    x[-1] = x[1]
    y = np.sin(x[:, 0]) + x[:, 1] ** 2
    alpha = np.full(len(x), 1e-5)
    model = GaussianProcess(3, 1).gps[0]
    model.alpha = alpha
    model.optimizer = None
    model.fit(x, y)
    theta = model.kernel_.theta
    other = theta + np.array([.1, -.1, .04, .02, -.05])
    f = likelihood(x, y, alpha)
    first, gradient = f(theta)
    value, other_gradient = f(other)
    exact, exact_gradient = model.log_marginal_likelihood(theta, eval_gradient=True)
    other_exact, other_exact_gradient = model.log_marginal_likelihood(other, eval_gradient=True)
    assert first == 0.
    np.testing.assert_allclose(value, exact-other_exact, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(gradient, -exact_gradient, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(other_gradient, -other_exact_gradient, rtol=1e-7, atol=1e-7)


def test_false_native_success_is_checked_and_repaired(monkeypatch):
    real_minimize = precise_gp.minimize
    calls = []
    def false_success(objective, initial, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            value, grad = objective(initial)
            return OptimizeResult(x=initial.copy(), fun=value, jac=grad, status=0,
                                  success=True, nit=1, message='relative reduction')
        return real_minimize(objective, initial, **kwargs)
    monkeypatch.setattr(precise_gp, 'minimize', false_success)
    model, records = precise_gp.projected_matern52_gp(1, 1)
    x = np.array([[0.], [.2], [.45], [.7], [1.]])
    y = np.sin(4*x)
    model.fit(x, y)
    assert records[0]['native_success']
    assert records[0]['theta_changed']
    assert records[0]['final_projected_gradient'] <= precise_gp.GTOL
    assert len(calls) > 1
    expected = model.gps[0].log_marginal_likelihood(model.gps[0].kernel_.theta)
    assert model.gps[0].log_marginal_likelihood_value_ == expected


def test_unresolved_fit_is_not_silently_accepted(monkeypatch):
    monkeypatch.setattr(precise_gp, '_refine', lambda *args: (None, 1., 'unresolved'))
    model, records = precise_gp.projected_matern52_gp(1, 1)
    with pytest.raises(RuntimeError, match='projected-gradient tolerance'):
        model.fit(np.array([[0.], [.5], [1.]]), np.array([[0.], [.2], [.8]]))
    assert len(records) == 1 and 'native_status' in records[0]


def test_precise_policy_preserves_query_budget_and_resume(tmp_path):
    def oracle(x):
        return np.column_stack((np.square(x[:, 0]) + x[:, 1],
                                np.square(1-x[:, 1]) + x[:, 0]))
    design = np.array([[.1, .2], [.3, .7], [.6, .4], [.9, .8]])
    contract = dict(identity='fixture.precise.gp', bounds=[[0., 0.], [1., 1.]],
                    n_obj=2, reference=[3., 3.])
    args = dict(**contract, method='dirhvego', seed=8, budget=8, batch=2,
                initial_design=design, initial_observations=oracle(design),
                initial_source='already evaluated', gp_recovery_policy=precise_gp.POLICY)
    full = run_mobo(oracle, **args, output=tmp_path/'full')
    run_mobo(oracle, **args, output=tmp_path/'partial', stop_after=6)
    resumed = resume_mobo(oracle, tmp_path/'partial/checkpoint.json', **contract,
                          output=tmp_path/'resumed')
    a = json.loads((tmp_path/'full/checkpoint.json').read_text())['state']
    b = json.loads((tmp_path/'resumed/checkpoint.json').read_text())['state']
    assert full['completed'] == resumed['completed'] == 8
    assert a['config']['gp_recovery_policy'] == b['config']['gp_recovery_policy'] == precise_gp.POLICY
    assert 'gp_longdouble_epsilon' in a['runtime']
    assert [item['boundary'] for item in b['gp_fits']] == [4, 6]
    assert all(gp['final_projected_gradient'] <= precise_gp.GTOL
               for batch in b['gp_fits'] for gp in batch['objectives'])
    np.testing.assert_array_equal(a['x'], b['x'])
    np.testing.assert_array_equal(a['y'], b['y'])
    assert full['primary_hv'] == resumed['primary_hv']


@pytest.mark.parametrize('method', ['psldirhvei', 'pslmobo'])
@pytest.mark.parametrize('n_obj', [2, 3])
def test_inherited_precise_policy_keeps_fits_and_resumes(tmp_path, method, n_obj):
    def oracle(x):
        values = [np.square(x[:, 0]) + x[:, 1],
                  np.square(1-x[:, 1]) + x[:, 0],
                  np.square(x[:, 0]-.5) + np.square(x[:, 1]-.2)]
        return np.column_stack(values[:n_obj])

    design = np.array([[.1, .2], [.3, .7], [.6, .4], [.9, .8]])
    contract = dict(identity='fixture.inherited.precise.gp',
                    bounds=[[0., 0.], [1., 1.]], n_obj=n_obj,
                    reference=[4.]*n_obj)
    args = dict(**contract, method=method, seed=8, budget=8, batch=2,
                initial_design=design, initial_observations=oracle(design),
                initial_source='already evaluated', gp_recovery_policy=precise_gp.POLICY,
                solver_options=dict(n_steps=2, n_pref_update=4, n_candidate=6))
    full = run_mobo(oracle, **args, output=tmp_path/'full')
    prefix = run_mobo(oracle, **args, output=tmp_path/'partial', stop_after=6)
    checkpoint = tmp_path/'partial/checkpoint.json'
    saved = json.loads(checkpoint.read_text())['state']
    resumed = resume_mobo(oracle, checkpoint, **contract,
                          output=tmp_path/'resumed')
    a = json.loads((tmp_path/'full/checkpoint.json').read_text())['state']
    b = json.loads((tmp_path/'resumed/checkpoint.json').read_text())['state']
    assert prefix['gp_recovery_policy'] == full['gp_recovery_policy'] == precise_gp.POLICY
    assert resumed['completed'] == resumed['charged'] == full['completed'] == 8
    assert resumed['reused_initial'] == 4 and resumed['new_attempted'] == 4
    assert b['config']['gp_recovery_policy'] == precise_gp.POLICY
    assert 'gp_longdouble_epsilon' in b['runtime']['base']
    assert any('precise_gp.py' in name for name in b['runtime']['base']['implementation'])
    assert [item['boundary'] for item in b['gp_fits']] == [4, 6]
    assert all(len(batch['objectives']) == n_obj for batch in b['gp_fits'])
    assert all(gp['final_projected_gradient'] <= precise_gp.GTOL
               for batch in b['gp_fits'] for gp in batch['objectives'])
    # Restore every committed row and fit exactly, including the first PSL batch.
    assert prefix['completed'] == saved['completed'] == 6
    for key in ('x', 'y'):
        np.testing.assert_array_equal(b[key][:6], saved[key])
    assert b['gp_fits'][:1] == saved['gp_fits']
    assert a['rng'] == b['rng']
    for state in (a, b):
        np.testing.assert_array_equal(state['x'][:4], design)
        np.testing.assert_array_equal(state['y'], oracle(np.asarray(state['x'])))

    # Independent CPU PSL runs can differ by a few float64 rounding errors.
    # Only compare newly computed unit-cube proposals and their HV with tolerance.
    tol = 64 * np.finfo(np.float64).eps
    np.testing.assert_allclose(a['x'][4:], b['x'][4:], rtol=0, atol=tol, equal_nan=False)
    assert full['primary_hv'] == pytest.approx(resumed['primary_hv'], rel=tol, abs=tol)


def test_inherited_precise_policy_rejects_unknown_policy_before_query(tmp_path):
    with pytest.raises(ValueError, match='GP recovery'):
        run_mobo(lambda _: pytest.fail('invalid policy queried'), method='pslmobo',
                 identity='fixture.invalid', bounds=[[0.], [1.]], n_obj=2,
                 reference=[3., 3.], output=tmp_path/'invalid', seed=1, budget=6,
                 batch=2, initial_design=np.array([[.1], [.5], [.9]]),
                 gp_recovery_policy='unknown')
    assert not (tmp_path/'invalid').exists()
