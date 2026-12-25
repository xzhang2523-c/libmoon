import copy

import cvxpy as cp
import numpy as np
import pytest
import torch

from libmoon.solver.gradient.methods.core.nash_mtl_core import NashMTLCore


def test_invalid_current_gram_warm_start_is_repaired_not_retained():
    gram = torch.tensor([[1., -.5], [-.5, 1.]], dtype=torch.float64)
    jacobian = torch.linalg.cholesky(gram)
    previous = np.array([1., 2.01])
    original = NashMTLCore(2, numerical_policy='author')
    original.prvs_alpha = previous.copy()
    original.get_weights(jacobian)
    assert 'unbounded' in original.last_diagnostics['solver_statuses'] or original.solver_exception_count
    core = NashMTLCore(2)
    core.prvs_alpha = previous.copy()
    actual = core.get_weights(jacobian).numpy()
    assert core.domain_reinitializations == 1
    assert core.solver_exception_count == core.nonoptimal_solver_count == 0
    assert set(core.last_diagnostics['solver_statuses']) == {'optimal'}
    assert np.all(actual > 0) and np.all(gram.numpy() @ actual > 0)
    np.testing.assert_allclose(actual, np.sqrt(2) * np.ones(2), atol=2e-5, rtol=2e-5)
    assert core.last_diagnostics['original_subproblem_certificates']


def test_soc_failure_happens_before_any_model_update(monkeypatch):
    model = torch.nn.Linear(2, 2)
    losses = model(torch.eye(2)).square().sum(0)
    core = NashMTLCore(2)
    before = copy.deepcopy(model.state_dict())
    def fail(**kwargs):
        raise cp.error.SolverError('forced ECOS failure')
    monkeypatch.setattr(core.prob, 'solve', fail)
    with pytest.raises(FloatingPointError, match='before a model update'):
        core.backward(losses, model.parameters())
    assert core.updates == 0 and core.solver_exception_count == 1
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_source_checkpoint_is_available_only_with_explicit_source_policy():
    old = NashMTLCore(2, numerical_policy='author')
    old.get_weights(torch.eye(2))
    state = old.state_dict()
    assert state['schema'] == 'libmoon.nashmtl.v1'
    NashMTLCore(2, numerical_policy='author').load_state_dict(state)
    with pytest.raises(ValueError, match='configuration'):
        NashMTLCore(2).load_state_dict(state)


def test_no_strict_common_direction_is_reported_as_failure():
    core = NashMTLCore(2)
    core.prvs_alpha = np.array([1., 2.])
    with pytest.raises(FloatingPointError, match='positive current-Gram'):
        core.get_weights(torch.tensor([[1.], [-1.]]))
    assert core.updates == 0


@pytest.mark.parametrize('tasks',[2,8,20])
def test_log_backend_keeps_original_bargaining_units(tasks):
    policy='log_cvxopt_domain_safe'
    scales=torch.logspace(-1,1,tasks,dtype=torch.float64)
    core=NashMTLCore(tasks,numerical_policy=policy)
    actual=core.get_weights(torch.diag(scales))
    torch.testing.assert_close(actual,1/scales,atol=2e-5,rtol=2e-5)
    assert set(core.last_diagnostics['solver_statuses'])=={'optimal'}
    assert core.config()['CVXOPT_abstol']==1e-10 and core.config()['max_iters']==100
    assert max(max(c['stationarity_error'],c['relative_complementarity'],c['dual_feasibility_error'])
               for c in core._certificates)<=1e-7
    state=core.state_dict();assert state['schema']=='libmoon.nashmtl.v7'
    restored=NashMTLCore(tasks,numerical_policy=policy);restored.load_state_dict(state)
    assert np.array_equal(restored.prvs_alpha,core.prvs_alpha)
    with pytest.raises(ValueError,match='configuration'):NashMTLCore(tasks).load_state_dict(state)


def test_log_backend_rejects_nonoptimal_native_status(monkeypatch):
    import cvxopt.solvers
    core=NashMTLCore(2,numerical_policy='log_cvxopt_domain_safe')
    monkeypatch.setattr(cvxopt.solvers,'cp',lambda *a,**kw:dict(status='unknown'))
    with pytest.raises(FloatingPointError,match='unknown'):core.get_weights(torch.eye(2))
    assert core.updates==0 and core.nonoptimal_solver_count==1


@pytest.mark.parametrize('policy', ['log_cvxopt_domain_safe', 'log_cvxopt_equilibrated'])
def test_log_backend_on_saved_real_cifar_failure_states(policy):
    from pathlib import Path
    with np.load(Path(__file__).parent/'fixtures/nash_cifar_certified_states.npz') as data:
        for i in range(len(data)//3):
            core=NashMTLCore(20,numerical_policy=policy)
            core.prvs_alpha=data[f'alpha{i}'].copy()
            core.normalization_factor=data[f'scale{i}'].copy()
            actual=core._solve(data[f'gram{i}'])
            assert np.isfinite(actual).all() and (actual>0).all()
            assert set(core._statuses)=={'optimal'}
            assert max(max(c['stationarity_error'],c['relative_complementarity'],c['dual_feasibility_error'])
                       for c in core._certificates)<=1e-7


@pytest.mark.parametrize('tasks', [2, 8, 20])
def test_equilibrated_log_backend_keeps_units_and_state(tasks):
    scales = torch.logspace(-1, 1, tasks, dtype=torch.float64)
    core = NashMTLCore(tasks, numerical_policy='log_cvxopt_equilibrated')
    actual = core.get_weights(torch.diag(scales))
    torch.testing.assert_close(actual, 1 / scales, atol=2e-5, rtol=2e-5)
    assert set(core._statuses) == {'optimal'}
    state = core.state_dict()
    assert state['schema'] == 'libmoon.nashmtl.v8'
    restored = NashMTLCore(tasks, numerical_policy='log_cvxopt_equilibrated')
    restored.load_state_dict(state)
    assert np.array_equal(restored.prvs_alpha, core.prvs_alpha)
    with pytest.raises(ValueError, match='configuration'):
        NashMTLCore(tasks, numerical_policy='log_cvxopt_domain_safe').load_state_dict(state)


def test_equilibrated_log_backend_rejects_nonoptimal_status(monkeypatch):
    import cvxopt.solvers
    core = NashMTLCore(2, numerical_policy='log_cvxopt_equilibrated')
    monkeypatch.setattr(cvxopt.solvers, 'cp', lambda *args, **kwargs: dict(status='unknown'))
    with pytest.raises(FloatingPointError, match='unknown'):
        core.get_weights(torch.eye(2))
    assert core.updates == 0 and core.nonoptimal_solver_count == 1


def test_equilibrated_log_backend_on_saved_epoch91_failure():
    from pathlib import Path
    with np.load(Path(__file__).parent / 'fixtures/nash_cifar_epoch91_failure.npz') as data:
        core = NashMTLCore(20, numerical_policy='log_cvxopt_equilibrated')
        core.prvs_alpha = data['alpha'].copy()
        core.normalization_factor = data['scale'].reshape(1).copy()
        actual = core._solve(data['gram'])
    assert np.isfinite(actual).all() and (actual > 0).all()
    assert set(core._statuses) == {'optimal'}
    assert core.config()['max_iters'] == 100 and core.config()['CVXOPT_feastol'] == 1e-10
    assert max(max(c['stationarity_error'], c['relative_complementarity'], c['dual_feasibility_error'])
               for c in core._certificates) <= 1e-7
