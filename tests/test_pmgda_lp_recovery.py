"""Certifiable recovery on saved LP failures, with an independent optimum."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from cvxopt import matrix
from scipy.optimize import linprog

from libmoon.problem.synthetic.dtlz import DTLZ2
from libmoon.solver.gradient.methods import pmgda_solver as pm
from libmoon.solver.gradient.methods.core.lp_validation import validate_lp_solution
from scripts.audit_cost_events import recount_events
from scripts.evaluation_costs import CostAudit

FIXTURES = Path(__file__).parent / 'fixtures' / 'pmgda_lp_recovery_20261009'
UNKNOWN_FIXTURES = Path(__file__).parent / 'fixtures' / 'pmgda_lp_unknown_20261010'
ORIGINAL_CASES = sorted(FIXTURES.glob('*.npz'))
CASES = ORIGINAL_CASES + sorted(UNKNOWN_FIXTURES.glob('*.npz'))


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def test_saved_failure_provenance_and_original_refusal():
    manifest = json.loads((FIXTURES / 'provenance.json').read_text(encoding='utf-8'))
    assert len(manifest['cases']) == len(ORIGINAL_CASES) == 3
    for case in manifest['cases']:
        path = FIXTURES / case['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == case['sha256']
        assert case['same_error_as_saved'] and case['objectives_bitwise_equal']
        assert case['original_status'] == 'algorithm_error'
        data = load(path)
        with pytest.raises(RuntimeError, match='inequality constraint violation'):
            validate_lp_solution(data['solution'], len(data['c']), data['a'], data['b'],
                                 data['equality'], data['target'])
        assert data['solution'][:-1].min() < -1e-7


def test_unknown_fixture_provenance_and_independent_feasible_witness():
    manifest = json.loads((UNKNOWN_FIXTURES / 'provenance.json').read_text(encoding='utf-8'))
    assert len(manifest['cases']) == 1
    case = manifest['cases'][0]
    path = UNKNOWN_FIXTURES / case['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == case['sha256']
    assert case['same_error_as_saved'] and case['objectives_bitwise_equal']
    assert case['original_status'] == 'algorithm_error'
    assert case['glpk_dual_status'] == 'unknown'
    assert case['glpk_dual_x_is_none']
    assert case['glpk_primal_status'] == 'optimal'
    assert case['highs_status'] == 0
    data = load(path)
    m = data['jacobian'].shape[0]
    witness = np.zeros(m + 2)
    witness[m] = 1.
    witness[-1] = np.max(data['a'][:m, m])
    validate_lp_solution(witness, len(data['c']), data['a'], data['b'],
                         data['equality'], data['target'])


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('path', CASES, ids=lambda p: p.stem)
def test_saved_correction_matches_independent_optimum(path, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    data = load(path)
    reference = linprog(data['c'], A_ub=data['a'], b_ub=data['b'],
                        A_eq=data['equality'], b_eq=data['target'],
                        bounds=[(None, None)] * len(data['c']), method='highs-ds',
                        options={'primal_feasibility_tolerance': 1e-9,
                                 'dual_feasibility_tolerance': 1e-9})
    assert reference.success, reference.message
    validate_lp_solution(reference.x, len(data['c']), data['a'], data['b'],
                         data['equality'], data['target'])
    jac = torch.tensor(data['jacobian'], dtype=torch.float64, device=device)
    diagnostics = {}
    alpha = pm.solve_pmgda(jac, data['constraint_derivative'], data['h_value'], .01, .95,
                          diagnostics=diagnostics)
    direction = (-alpha @ jac).cpu().numpy()
    g = data['constraint_derivative'] @ data['jacobian']
    assert np.isfinite(direction).all()
    assert g @ direction <= -.95 * np.linalg.norm(g) + 1e-7 * max(1., np.linalg.norm(g))
    assert np.linalg.norm(direction) <= 1. + 1e-7
    np.testing.assert_allclose(np.max(data['jacobian'] @ direction), reference.fun,
                               atol=2e-6, rtol=1e-6)
    assert diagnostics['lp_calls'] in (1, 2)
    assert diagnostics.get('lp_fallbacks', 0) == diagnostics['lp_calls'] - 1
    assert diagnostics['lp_validation']['tolerance'] == 1e-7
    assert diagnostics['lp_validation']['inequality_scaled_residual'] <= 1e-7
    assert diagnostics['lp_validation']['equality_scaled_residual'] <= 1e-7


def test_recovery_preserves_problem_tolerance_and_counts_both_calls(monkeypatch):
    original = pm.solvers.lp
    original_options = dict(pm.solvers.options)
    calls = []

    def reject_first(*args, **kwargs):
        calls.append((tuple(np.asarray(v).copy() for v in args), kwargs))
        result = original(*args, **kwargs)
        if len(calls) == 1:
            return {'status': 'optimal', 'x': matrix([-1e-4, 1.0001, 0., 1.])}
        return result

    monkeypatch.setattr(pm.solvers, 'lp', reject_first)
    jac = torch.eye(2, dtype=torch.float64)
    diagnostics = {}
    with CostAudit(DTLZ2(n_var=12, n_obj=3), 0) as audit:
        alpha = pm.solve_pmgda(jac, np.array([1., -1.]), 1., .01, .5,
                              diagnostics=diagnostics)
    direction = (-alpha @ jac).numpy()
    assert np.array([1., -1.]) @ direction <= -.5 * np.sqrt(2.) + 1e-7
    assert len(calls) == 2
    assert [k['options']['glpk']['meth'] for _, k in calls] == ['GLP_DUAL', 'GLP_PRIMAL']
    for first, second in zip(calls[0][0], calls[1][0]):
        np.testing.assert_array_equal(first, second)
    for _, options in calls:
        assert options['options']['glpk']['tol_bnd'] == 1e-9
        assert options['options']['glpk']['tol_dj'] == 1e-9
    assert diagnostics['lp_calls'] == 2 and diagnostics['lp_fallbacks'] == 1
    assert diagnostics['lp_validation_rejections'] == 1
    assert diagnostics['lp_validation_last_rejected']['inequality_scaled_residual'] > 1e-7
    assert diagnostics['lp_validation']['tolerance'] == 1e-7
    observed = recount_events(audit.events)
    assert observed['solver_requests'] == observed['cvxopt_lp_calls'] == 2
    assert observed['glpk_backend_calls'] == 2
    assert observed['failed_events'] == 0
    assert pm.solvers.options == original_options


def test_two_uncertified_solutions_are_rejected_without_further_retry(monkeypatch):
    calls = []

    def invalid(*args, **kwargs):
        calls.append(kwargs['options']['glpk']['meth'])
        return {'status': 'optimal', 'x': matrix([-1e-4, 1.0001, 0., 1.])}

    monkeypatch.setattr(pm.solvers, 'lp', invalid)
    diagnostics = {}
    with pytest.raises(RuntimeError, match='invalid solution'):
        pm.solve_pmgda(torch.eye(2, dtype=torch.float64), np.array([1., -1.]),
                       1., .01, .5, diagnostics=diagnostics)
    assert calls == ['GLP_DUAL', 'GLP_PRIMAL']
    assert diagnostics['lp_calls'] == 2 and diagnostics['lp_fallbacks'] == 1
    assert diagnostics['lp_validation_rejections'] == 2


@pytest.mark.parametrize('unknown_has_variables', [False, True])
def test_unknown_recovery_preserves_inputs_certificates_and_physical_costs(monkeypatch, unknown_has_variables):
    original = pm.solvers.lp
    original_options = dict(pm.solvers.options)
    calls = []

    def unknown_first(*args, **kwargs):
        calls.append((tuple(np.asarray(v).copy() for v in args), kwargs))
        result = original(*args, **kwargs)
        if len(calls) == 1:
            # Variables supplied with unknown must never bypass status checking.
            return {'status': 'unknown', 'x': matrix([0., 0., 1., 0.]) if unknown_has_variables else None}
        return result

    monkeypatch.setattr(pm.solvers, 'lp', unknown_first)
    jac = torch.eye(2, dtype=torch.float64)
    diagnostics = {}
    with CostAudit(DTLZ2(n_var=12, n_obj=3), 0) as audit:
        alpha = pm.solve_pmgda(jac, np.array([1., -1.]), 1., .01, .5,
                              diagnostics=diagnostics)
    direction = (-alpha @ jac).numpy()
    assert np.array([1., -1.]) @ direction <= -.5 * np.sqrt(2.) + 1e-7
    assert [options['options']['glpk']['meth'] for _, options in calls] == ['GLP_DUAL', 'GLP_PRIMAL']
    for first, second in zip(calls[0][0], calls[1][0]):
        np.testing.assert_array_equal(first, second)
    for _, options in calls:
        assert options['options']['glpk']['tol_bnd'] == 1e-9
        assert options['options']['glpk']['tol_dj'] == 1e-9
    assert diagnostics['lp_calls'] == 2 and diagnostics['lp_fallbacks'] == 1
    assert diagnostics['lp_nonoptimal'] == 1
    assert diagnostics.get('lp_validation_rejections', 0) == 0
    assert diagnostics['lp_validation']['tolerance'] == 1e-7
    observed = recount_events(audit.events)
    assert observed['solver_requests'] == observed['cvxopt_lp_calls'] == 2
    assert observed['glpk_backend_calls'] == 2
    assert pm.solvers.options == original_options


def test_unknown_then_uncertified_primal_solution_is_rejected(monkeypatch):
    calls = []

    def backend(*args, **kwargs):
        calls.append(kwargs['options']['glpk']['meth'])
        if len(calls) == 1:
            return {'status': 'unknown', 'x': None}
        return {'status': 'optimal', 'x': matrix([-1e-4, 1.0001, 0., 1.])}

    monkeypatch.setattr(pm.solvers, 'lp', backend)
    diagnostics = {}
    with pytest.raises(RuntimeError, match='invalid solution'):
        pm.solve_pmgda(torch.eye(2, dtype=torch.float64), np.array([1., -1.]),
                       1., .01, .5, diagnostics=diagnostics)
    assert calls == ['GLP_DUAL', 'GLP_PRIMAL']
    assert diagnostics['lp_nonoptimal'] == 1
    assert diagnostics['lp_validation_rejections'] == 1


@pytest.mark.parametrize('status', ['unknown', 'primal infeasible', 'dual infeasible'])
@pytest.mark.parametrize('after_refusal', [False, True])
def test_nonoptimal_status_is_never_accepted(monkeypatch, status, after_refusal):
    calls = []

    def backend(*args, **kwargs):
        calls.append(kwargs['options']['glpk']['meth'])
        if after_refusal and len(calls) == 1:
            return {'status': 'optimal', 'x': matrix([-1e-4, 1.0001, 0., 1.])}
        return {'status': status, 'x': None}

    monkeypatch.setattr(pm.solvers, 'lp', backend)
    diagnostics = {}
    with pytest.raises(RuntimeError, match=f'correction LP failed: {status}'):
        pm.solve_pmgda(torch.eye(2, dtype=torch.float64), np.array([1., -1.]),
                       1., .01, .5, diagnostics=diagnostics)
    expected_calls = 2 if status == 'unknown' or after_refusal else 1
    assert len(calls) == expected_calls
    assert diagnostics['lp_nonoptimal'] == expected_calls - int(after_refusal)
    assert diagnostics.get('lp_fallbacks', 0) == expected_calls - 1
