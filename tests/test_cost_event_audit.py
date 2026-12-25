"""Corruption tests for independent archived computation-cost accounting."""
import copy
import pytest

from scripts.audit_cost_events import recount_events, verify_costs


def fixture():
    events = [dict(id=0, parent=None, kind='objective_batch', status='ok'),
              dict(id=1, parent=None, kind='cvxpy_solve', status='ok'),
              dict(id=2, parent=1, kind='cvxopt_lp', status='ok'),
              dict(id=3, parent=2, kind='glpk_lp', status='ok'),
              dict(id=4, parent=None, kind='cvxopt_qp', status='ok'),
              dict(id=5, parent=None, kind='objective_batch', status='ok')]
    counts = dict(objective_batches=2, jacobian_batches=0, autograd_vjp_calls=0,
                  autograd_backward_calls=0, cvxpy_calls=1, cvxopt_lp_calls=1,
                  cvxopt_qp_calls=1, glpk_backend_calls=1, solver_requests=2,
                  failed_events=0, objective_points=8, gradient_enabled_points=4, no_grad_points=4)
    return events, counts


def test_nested_backend_calls_are_one_solver_request():
    events, counts = fixture()
    result = verify_costs(events, counts, [4, 4], expected_points=8, gradient_points=4)
    assert result['solver_requests'] == 2
    assert sum(result[k] for k in ['cvxpy_calls','cvxopt_lp_calls','cvxopt_qp_calls','glpk_backend_calls']) == 4


@pytest.mark.parametrize('change', [dict(id=7), dict(parent=3), dict(parent=-1), dict(parent=True),
                                   dict(kind='unknown'), dict(status='running'), dict(status='failed')])
def test_corrupted_event_tree_rejected(change):
    events, _ = fixture()
    events[3].update(change)
    with pytest.raises(ValueError):
        recount_events(events)


@pytest.mark.parametrize('field', ['solver_requests', 'glpk_backend_calls', 'objective_batches',
                                 'objective_points', 'gradient_enabled_points', 'no_grad_points'])
def test_changed_totals_rejected(field):
    events, counts = fixture()
    counts[field] += 1
    with pytest.raises(ValueError):
        verify_costs(events, counts, [4,4], expected_points=8, gradient_points=4)


@pytest.mark.parametrize('rows', [[8], [3,4], [0,8], [4.,4.], [[4,4]]])
def test_missing_malformed_or_short_batches_rejected(rows):
    events, counts = fixture()
    with pytest.raises(ValueError):
        verify_costs(events, counts, rows, expected_points=8, gradient_points=4)


def test_failed_calls_can_be_recounted_but_not_accepted_as_success():
    events, _ = fixture()
    events = copy.deepcopy(events)
    events[2]['status'] = 'failed'
    assert recount_events(events, require_success=False)['failed_events'] == 1
    with pytest.raises(ValueError, match='failed call'):
        recount_events(events)
