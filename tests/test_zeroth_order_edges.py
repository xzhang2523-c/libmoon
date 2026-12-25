"""Query accounting and failure boundaries for the public value-only ES loop."""
import copy

import numpy as np
import pytest

from libmoon.solver.zeroth_order import VectorValueOracle, ZerothOrderMOO


def quadratic(x):
    return np.column_stack((np.square(x).sum(1), np.square(x - 1).sum(1)))


@pytest.mark.parametrize('change', [dict(n_var=0), dict(n_var=.5), dict(n_var=True),
    dict(n_obj=0), dict(n_obj=1.5), dict(n_obj=False),
    dict(query_budget=0), dict(query_budget=2.5), dict(query_budget=True), dict(identity='')])
def test_oracle_rejects_noninteger_dimensions_and_budget(change):
    options = dict(n_var=1, n_obj=2, identity='fixed-quadratic', query_budget=20)
    with pytest.raises(ValueError):
        VectorValueOracle(quadratic, **(options | change))


def test_oracle_invalid_inputs_cost_nothing_but_invalid_outputs_are_charged():
    calls = []
    def invalid(x):
        calls.append(x.copy())
        x[:] = 9
        return [[float('nan'), 1.]]
    oracle = VectorValueOracle(invalid, 1, 2, 'failure-accounting', 1)
    for x in ([0.], [[0., 1.]], [[float('inf')]]):
        with pytest.raises(ValueError, match='point'):
            oracle.value(x)
    assert oracle.queries == 0 and calls == []
    x = np.array([[.2]])
    with pytest.raises(ValueError, match='return finite'):
        oracle.value(x, reporting=True)
    assert x[0, 0] == .2 and oracle.queries == oracle.reporting_queries == 1
    with pytest.raises(RuntimeError, match='exhausted'):
        oracle.value(x)
    assert len(calls) == 1


@pytest.mark.parametrize('options', [dict(x0=[.1, .2]), dict(x0=[float('nan')]),
    dict(directions=0), dict(directions=1.5), dict(sigma=0), dict(step_size=float('nan')),
    dict(method='unknown'), dict(weights=[.5, .5]),
    dict(method='ls', weights=[-.1, 1.1]), dict(method='ls', weights=[.2, .2]),
    dict(method='ls', weights=[float('nan'), 0.]), dict(bounds=([1.], [0.])),
    dict(bounds=([.5], [1.])), dict(bounds=([0., 0.], [1., 1.])),
    dict(bounds=([0.], [float('inf')]))])
def test_solver_rejects_invalid_configuration_without_query(options):
    oracle = VectorValueOracle(quadratic, 1, 2, 'validation', 30)
    with pytest.raises(ValueError):
        ZerothOrderMOO(oracle, **(dict(x0=[.2]) | options))
    assert oracle.queries == 0


@pytest.mark.parametrize('failure_call,reason', [(2, 'oracle_or_estimator_failure'), (6, 'oracle_reporting_failure')])
def test_failed_search_and_reporting_preserve_last_commit_and_ambient_rng(failure_call, reason, tmp_path):
    calls = []
    def callback(x):
        calls.append(x.copy())
        if len(calls) == failure_call:
            raise RuntimeError('controlled callback failure')
        return quadratic(x)
    solver = ZerothOrderMOO(VectorValueOracle(callback, 1, 2, 'counted-failure', 30), [.2],
                            directions=2, seed=7)
    original = solver.x.copy()
    np.random.seed(19)
    expected = np.random.RandomState(19).rand(5)
    with pytest.raises(RuntimeError, match='controlled'):
        solver.step()
    np.testing.assert_array_equal(np.random.rand(5), expected)
    assert solver.failed and solver.stop_reason == reason and solver.updates == 0
    assert solver.oracle.queries == failure_call and len(solver.history) == 1
    np.testing.assert_array_equal(solver.x, original)
    checkpoint = tmp_path / 'failed.json'
    solver.save(checkpoint)
    saved = checkpoint.read_bytes()
    loaded = ZerothOrderMOO.load(checkpoint, callback, expected_oracle_id='counted-failure')
    with pytest.raises(RuntimeError, match='inspection'):
        loaded.step()
    assert len(calls) == failure_call
    with pytest.raises(FileExistsError):
        loaded.save(checkpoint)
    assert checkpoint.read_bytes() == saved
    state = copy.deepcopy(solver.state_dict())
    state['schema'] = 'wrong'
    with pytest.raises(ValueError, match='identity'):
        ZerothOrderMOO.from_state_dict(state, callback, expected_oracle_id='counted-failure')


def test_ls_projection_matches_independent_antithetic_estimate_and_budget():
    seed, directions = 8, 3
    oracle = VectorValueOracle(quadratic, 1, 2, 'paired-quadratic', 8)
    solver = ZerothOrderMOO(oracle, [.2], method='ls', weights=[.75, .25], seed=seed,
                            directions=directions, step_size=10., bounds=([0.], [1.]))
    noise = np.random.RandomState(seed).normal(size=(directions, 1))
    jac = np.array([[.4], [-1.6]]) * np.mean(noise**2)
    expected = np.clip(np.array([.2]) - 10. * (np.array([.75, .25]) @ jac), 0., 1.)
    result = solver.run(4)
    np.testing.assert_allclose(solver.x, expected, rtol=0, atol=1e-14)
    assert result['updates'] == 1 and result['stop_reason'] == 'query_budget'
    assert result['search_vector_queries'] == 6 and result['reporting_vector_queries'] == 2
    assert result['vector_queries'] == oracle.query_budget == 8
    np.testing.assert_array_equal(result['final_objectives'], quadratic(expected[None])[0])
    with pytest.raises(ValueError, match='nonnegative integer'):
        solver.run(-1)
