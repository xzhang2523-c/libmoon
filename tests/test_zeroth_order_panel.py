"""Query budgets, value-only search and exact boundary recovery."""
import json

import numpy as np
import pytest

from libmoon.solver.zeroth_order_panel import FiniteValueRun, archive_metrics, verify_saved


@pytest.mark.parametrize('problem', ['vlmop2', 'convex2'])
def test_paired_start_budget_and_saved_value_replay(tmp_path, problem):
    starts = []
    for method, expected in [('es_mgda', 100), ('sobol', 110)]:
        run = FiniteValueRun(problem, method, 902, 110)
        # Search sees a vector-value oracle; Torch autograd is not used.
        assert not hasattr(run.oracle, 'gradient')
        starts.append(run.initial.copy())
        result = run.run()
        assert result['actual_vector_queries'] == expected
        assert result['failed_oracle_attempts'] == 0
        assert result['search_queries'] + result['reporting_queries'] == expected
        assert [r['query'] for r in run.ledger] == list(range(1, expected + 1))
        saved = run.save(tmp_path / (method + '.json'))
        replay = verify_saved(saved)
        assert replay['diagnostic_vector_evaluations'] == expected
        assert replay['archive']['hypervolume'] >= 0
    np.testing.assert_array_equal(*starts)


@pytest.mark.parametrize('method', ['es_mgda', 'sobol'])
def test_fresh_load_makes_no_query_and_continuation_is_exact(tmp_path, method):
    continuous = FiniteValueRun('convex2', method, 901, 133)
    continuous.run()
    interrupted = FiniteValueRun('convex2', method, 901, 133)
    interrupted.run(pause_at_queries=67)
    saved = interrupted.save(tmp_path / 'prefix.json')
    before = json.loads(saved.read_text(encoding='utf-8'))
    resumed = FiniteValueRun.load(saved)
    assert resumed.state_dict() == before
    resumed.run()
    assert resumed.state_dict() == continuous.state_dict()


def test_failed_query_is_preserved_and_blocks_resume(tmp_path):
    run = FiniteValueRun('vlmop2', 'sobol', 903, 5)
    def fail(x):
        raise ArithmeticError('controlled oracle failure')
    run.problem.evaluate = fail
    with pytest.raises(ArithmeticError):
        run.step()
    assert run.oracle.queries == 2 and run.ledger[-1]['status'] == 'failed'
    saved = run.save(tmp_path / 'failure.json')
    with pytest.raises(ValueError, match='successful saved boundary'):
        FiniteValueRun.load(saved)


def test_feasible_archive_and_hv_use_observations_only():
    state = {'spec': {'reference': [4., 4.]}, 'ledger': [
        {'objectives': [1., 3.], 'feasible': True},
        {'objectives': [3., 1.], 'feasible': True},
        {'objectives': [0., 0.], 'feasible': False},
        {'objectives': [2., 2.], 'feasible': True},
        {'objectives': [3., 3.], 'feasible': True}]}
    assert archive_metrics(state)['hypervolume'] == 6.
    assert archive_metrics(state, queries=3)['hypervolume'] == 5.
    assert archive_metrics(state)['nondominated_count'] == 3
