"""Public finite-step PMGDA contract, separate from the legacy Adam tests."""
import numpy as np
import pytest
import torch

from libmoon.solver.gradient.methods.pmgda_solver import PMGDASolver


class PositiveQuadratic:
    problem_name = 'VLMOP1'

    def __init__(self, objectives=2, bounded=True):
        self.n_var = self.n_obj = objectives
        self.calls = 0
        if bounded:
            self.lbound, self.ubound = np.zeros(objectives), np.ones(objectives)

    def evaluate(self, x):
        self.calls += 1
        scale = torch.arange(1, self.n_obj + 1, dtype=x.dtype, device=x.device)
        return 2 + scale * x.square() + .3 * x.sum(dim=1, keepdim=True)


def ray_distance(values, preference):
    ray = preference / np.linalg.norm(preference)
    return np.linalg.norm(values - (values @ ray) * ray)


@pytest.mark.parametrize('m', [2, 3, 5])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('branch', ['correction', 'prediction'])
def test_default_step_respects_actual_objective_and_preference_acceptance(m, dtype, branch, monkeypatch):
    # An Adam step may break these finite-step conditions. The default must
    # retain its directional acceptance rule rather than silently using Adam.
    import libmoon.solver.gradient.methods.base_solver as base

    def forbid_adam(*args, **kwargs):
        raise AssertionError('default directional update must not instantiate Adam')

    monkeypatch.setattr(base, 'Adam', forbid_adam)
    problem = PositiveQuadratic(m)
    x = torch.linspace(.35, .6, m, dtype=dtype)[None]
    before = x.clone()
    f0 = problem.evaluate(x).numpy()[0]
    pref = (np.linspace(.2, .8, m) if branch == 'correction'
            else f0 + np.resize([.001, -.002], m))
    pref = torch.as_tensor(pref[None], dtype=dtype)
    solver = PMGDASolver(problem, pref, n_epoch=1, step_size=.2, tol=None, hv_ref=[10]*m)
    h0 = ray_distance(f0, pref.numpy()[0])
    assert (h0 > solver.h_tol) == (branch == 'correction')
    result = solver.solve(x)
    f1 = result['y'][0]
    h1 = ray_distance(f1, pref.numpy()[0])
    assert result['update_rule'] == 'pmgda_directional_backtracking.v2'
    assert result['step_diagnostics']['accepted_steps'] == 1
    assert np.max(abs(result['x'] - before.numpy())) > 0
    if branch == 'correction':
        assert h1 < h0
    else:
        assert h1 <= solver.h_tol
        roundoff = 32 * torch.finfo(dtype).eps * np.maximum(abs(f0), 1)
        assert (f1 <= f0 + roundoff).all()
        assert solver.pmgda_core.diagnostics['prediction_steps'] == 1
    torch.testing.assert_close(x, before, rtol=0, atol=0)
    assert result['step_diagnostics']['objective_value_calls'] == problem.calls - 1


@pytest.mark.parametrize('timing', ['pre_update', 'post_update'])
def test_history_is_optional_and_observes_the_requested_boundary(timing):
    x = torch.tensor([[.25, .6]], dtype=torch.float64)
    pref = torch.tensor([[.3, .7]], dtype=torch.float64)
    problems = [PositiveQuadratic(), PositiveQuadratic()]
    results = []
    for problem, record in zip(problems, (True, False)):
        solver = PMGDASolver(problem, pref, n_epoch=3, tol=None, step_size=.02,
                              hv_ref=[10, 10], record_history=record)
        solver.history_timing = timing
        results.append(solver.solve(x))
    recorded, silent = results
    np.testing.assert_array_equal(recorded['x'], silent['x'])
    np.testing.assert_array_equal(recorded['y'], silent['y'])
    assert silent['y_history'] == silent['hv_history'] == silent['step_norm_history'] == []
    assert len(recorded['y_history']) == len(recorded['hv_history']) == len(recorded['step_norm_history']) == 3
    expected = (2 + np.arange(1, 3) * x.numpy()**2 + .3 * x.numpy().sum()
                if timing == 'pre_update' else recorded['y'])
    np.testing.assert_array_equal(recorded['y_history'][0 if timing == 'pre_update' else -1], expected)
    for result, problem in zip(results, problems):
        assert result['history_timing'] == timing
        assert result['step_diagnostics']['objective_value_calls'] == problem.calls


def test_unbounded_problem_keeps_stationary_rows_and_updates_other_rows():
    problem = PositiveQuadratic(bounded=False)
    x = torch.tensor([[0., 0.], [.4, .6]], dtype=torch.float64)
    # Use genuinely stationary objectives on the first row, not a detached graph.
    def evaluate(value):
        problem.calls += 1
        return 2 + value.square()

    problem.evaluate = evaluate
    pref = torch.full_like(x, .5)
    result = PMGDASolver(problem, pref, n_epoch=2, step_size=.02, tol=None,
                         hv_ref=[10, 10]).solve(x)
    np.testing.assert_array_equal(result['x'][0], x.numpy()[0])
    assert np.max(abs(result['x'][1] - x.numpy()[1])) > 0
    assert result['step_diagnostics']['objective_value_calls'] == problem.calls


@pytest.mark.parametrize('epochs', [0, 1])
def test_float64_numpy_preference_and_identity_objectives(epochs):
    problem = PositiveQuadratic(bounded=False)
    problem.evaluate = lambda x: x
    x = torch.tensor([[.8, .2]], dtype=torch.float64)
    pref = np.array([[.8, .2]], dtype=np.float64)
    result = PMGDASolver(problem, pref, n_epoch=epochs, tol=None, hv_ref=[2, 2]).solve(x)
    assert result['x'].dtype == result['y'].dtype == np.float64
    np.testing.assert_array_equal(result['x'], result['y'])
    assert np.isfinite(result['x']).all()


@pytest.mark.parametrize('bad_bounds', ['missing', 'shape', 'inverted', 'nonfinite'])
def test_invalid_bounds_fail_before_objective_evaluation(bad_bounds):
    problem = PositiveQuadratic()
    if bad_bounds == 'missing':
        del problem.ubound
    elif bad_bounds == 'shape':
        problem.lbound = np.zeros((1, 2))
    elif bad_bounds == 'inverted':
        problem.lbound = np.full(2, 2.)
    else:
        problem.ubound = np.array([1., np.inf])
    solver = PMGDASolver(problem, torch.tensor([[.3, .7]]), n_epoch=1, hv_ref=[5, 5])
    with pytest.raises(ValueError, match='bound'):
        solver.solve(torch.tensor([[.2, .4]]))
    assert problem.calls == 0


def test_stationary_preference_stop_counts_every_evaluation():
    problem = PositiveQuadratic()
    def stationary(x):
        problem.calls += 1
        return 1 + 0*x
    problem.evaluate = stationary
    result = PMGDASolver(problem, torch.full((1, 2), .5), n_epoch=3,
                         tol=1e-4, hv_ref=[5, 5]).solve(torch.tensor([[.2, .4]]))
    assert result['n_iter'] == 1
    assert result['stop_reason'] == 'step_tolerance_and_preference'
    assert result['preference_satisfied'] == [True]
    assert result['step_diagnostics']['objective_value_calls'] == problem.calls


def test_nonfinite_trial_backtracks_without_accepting_the_invalid_state():
    class NonfiniteTrial(PositiveQuadratic):
        def evaluate(self, x):
            values = super().evaluate(x)
            return torch.full_like(values, float('nan')) if self.calls == 2 else values

    problem = NonfiniteTrial()
    x = torch.tensor([[.25, .6]], dtype=torch.float64)
    result = PMGDASolver(problem, torch.tensor([[.3, .7]], dtype=torch.float64),
                         n_epoch=1, tol=None, step_size=.02, hv_ref=[10, 10]).solve(x)
    assert result['step_diagnostics']['rejected_trials'] >= 1
    assert result['step_diagnostics']['accepted_steps'] == 1
    assert np.isfinite(result['x']).all() and np.isfinite(result['y']).all()
    assert result['step_diagnostics']['objective_value_calls'] == problem.calls


@pytest.mark.parametrize('case,x,preference', [
    ('convex2', [0.43768444638851317, -0.5478009319721862],
     [0.5848256361922715, 0.4151743638077286]),
    ('convex2', [-0.319616404114049, -0.24791036653057044],
     [0.4151743638077286, 0.5848256361922713]),
    ('convex3', [0.5416631488691238, -0.12272199504800312, 0.35953226011794376],
     [0.26711844532960877, 0.2733260910799579, 0.45955546359043337]),
    ('convex3', [-0.09048244475587312, -0.33280466166921735, 0.17759428726284104],
     [0.2154551407989522, 0.3451211525867715, 0.43942370661427643]),
    ('convex3', [0.5037131389345243, 0.3932451050205797, 0.11854550468876554],
     [0.32569537266883075, 0.21112596270129208, 0.46317866462987717]),
])
def test_tangent_at_ray_boundary_accepts_inward_common_descent(case, x, preference):
    from libmoon.problem.synthetic.property_cases import make_property_case
    from libmoon.solver.gradient.methods.pmgda_solver import constraint
    from libmoon.util.ray_boundary import ray_band_state

    problem = make_property_case(case)
    initial = torch.tensor([x], dtype=torch.float64)
    ray = torch.tensor([preference], dtype=torch.float64)
    before = problem.evaluate(initial)[0]
    common = dict(n_epoch=1, step_size=.03, tol=None, hv_ref=[1000]*problem.n_obj,
                  record_history=False)
    legacy = PMGDASolver(problem, ray, update_rule='directional_backtracking_v1', **common).solve(initial)
    np.testing.assert_array_equal(legacy['x'], initial.numpy())
    assert legacy['update_rule'] == 'pmgda_directional_backtracking.v1'
    assert legacy['step_diagnostics']['stalled_steps'] == 1

    solver = PMGDASolver(problem, ray, **common)
    result = solver.solve(initial)
    assert result['step_diagnostics']['inward_fallback_steps'] == 1
    assert np.linalg.norm(result['x']-initial.numpy()) > 1e-6
    assert (result['y'][0] < before.numpy()).all()
    after = torch.tensor(result['y'][0], dtype=torch.float64)
    distance = float(constraint(after, ray[0]))
    assert ray_band_state(after, ray[0], solver.h_tol, distance)[1]
