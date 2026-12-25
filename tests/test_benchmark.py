import json

import numpy as np
import pytest
import torch

from libmoon.problem.synthetic.vlmop import VLMOP1, VLMOP2
from libmoon.solver.psl.core_psl import BasePSLSolver
from scripts.benchmark_vlmop1 import analytic_front, metrics, pareto_set_distance, run_one


@pytest.mark.parametrize('n_var', [2, 10])
def test_vlmop_names_and_analytic_weighted_sum_optima(n_var):
    assert VLMOP1(n_var).problem_name == 'VLMOP1'
    assert VLMOP2(n_var).problem_name == 'VLMOP2'
    t = np.linspace(0, 1, 21)
    x = np.repeat(((2 * t - 1) / np.sqrt(n_var))[:, None], n_var, axis=1)
    np.testing.assert_allclose(VLMOP1(n_var).evaluate(x), analytic_front(21), atol=1e-12)
    np.testing.assert_allclose(pareto_set_distance(x), 0, atol=1e-15)
    # The weighted objective gradient vanishes at each exact minimizer.
    variable = torch.tensor(x, requires_grad=True)
    w = torch.tensor(np.column_stack((t, 1 - t)))
    (VLMOP1(n_var).evaluate(variable) * w).sum().backward()
    torch.testing.assert_close(variable.grad, torch.zeros_like(variable), atol=1e-12, rtol=0)


def test_metrics_known_hv_and_dominated_points():
    front = np.array([[0., 1.], [1., 0.]])
    result = metrics(front, front, [1.1, 1.1])
    assert result['hv'] == pytest.approx(0.21)
    assert result['igd'] == result['gd'] == 0
    dominated = metrics(np.vstack((front, [1, 1])), front, [1.1, 1.1])
    assert dominated['hv'] == result['hv']
    assert dominated['igd'] == 0 and dominated['gd'] > 0
    assert dominated['nondominated_unique'] == 2


def test_metrics_reject_nonfinite_and_exact_projection():
    with pytest.raises(FloatingPointError):
        metrics(np.array([[np.nan, 0.]]), analytic_front(), [1.1, 1.1])
    # Orthogonal residual to the line segment and projection beyond its endpoint.
    np.testing.assert_allclose(pareto_set_distance([[1., -1.], [2., 2.]]),
                               [np.sqrt(2), 2 * np.sqrt(2) - 1])


def test_psl_callback_observes_updates_without_changing_training():
    torch.manual_seed(7)
    np.random.seed(7)
    first = BasePSLSolver(VLMOP1(3), epoch=3, batch_size=4, device='cpu', solver_name='agg_ls')
    model, _ = first.solve()
    torch.manual_seed(7)
    np.random.seed(7)
    second = BasePSLSolver(VLMOP1(3), epoch=3, batch_size=4, device='cpu', solver_name='agg_ls')
    seen = []
    second.solve(lambda epoch, current, loss: seen.append((epoch, loss)))
    assert [step for step, _ in seen] == [1, 2, 3]
    assert np.isfinite([value for _, value in seen]).all()
    for expected, actual in zip(model.parameters(), second.model.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize('scaled', [False, True])
def test_epo_records_failure_without_substituting_an_algorithm(monkeypatch, scaled):
    from libmoon.solver.gradient.methods.epo_solver import EPO_LP
    solver = EPO_LP(2, 2, np.ones(2), lp_scaling=scaled)

    def fail(self, **kwargs):
        from cvxpy.error import SolverError
        raise SolverError('Forced LP failure')

    import cvxpy as cp
    monkeypatch.setattr(cp.Problem, 'solve', fail)
    with pytest.raises(RuntimeError, match='no fallback'):
        solver.get_alpha(np.ones(2), np.eye(2))
    assert solver.fallback_count == 0
    assert solver.failure_count == 1


@pytest.mark.integration
@pytest.mark.parametrize('method', ['grad_ls', 'grad_epo', 'grad_umod', 'psl_ls', 'psl_epo'])
def test_benchmark_artifacts_and_resume(method, tmp_path):
    config = dict(n_var=3, solutions=4, batch_size=4, steps=3, gradient_lr=0.01,
                  psl_lr=0.001, preference_epsilon=0.01, reference_points=101,
                  hv_reference=[1.1, 1.1], checkpoint_interval=1,
                  umod_interval=1, umod_fit_steps=2, umod_adjust_steps=2)
    result = run_one(method, 0, config, tmp_path)
    assert result['status'] == 'ok', result
    assert [p['step'] for p in result['history']] == [0, 1, 2, 3]
    folder = tmp_path / 'runs' / method / 'seed-0'
    raw = np.load(folder / 'solutions.npz')
    np.testing.assert_allclose(raw['y'], VLMOP1(3).evaluate(raw['x']), atol=1e-6)
    if method.startswith('grad_'):
        np.testing.assert_array_equal(raw['objective_history'][-1], raw['y'])
    assert json.loads((folder / 'result.json').read_text()) == result
    assert run_one(method, 0, config, tmp_path) == result
    with pytest.raises(ValueError, match='mix protocols'):
        run_one(method, 0, dict(config, steps=4), tmp_path)
