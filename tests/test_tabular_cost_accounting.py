import pytest

from scripts.tabular_cost_accounting import summarize_costs


def row(**changes):
    return dict(dict(phase='evaluation', dataset='adult', scheme='bank', status='completed',
                     model_count=11, completed_optimizer_updates=110,
                     completed_training_examples=1100, elapsed_with_io=2.), **changes)


def test_failed_work_included_blocked_separate_and_missing_time_unknown():
    result = summarize_costs([row(), row(status='algorithm_error',completed_optimizer_updates=3,
            completed_training_examples=30,elapsed_with_io=None),
            dict(phase='evaluation',dataset='adult',scheme='bank',status='development_failed')])
    group = result['groups'][0]
    assert group['recorded_trials'] == 3 and group['completed_trials'] == 1
    assert group['failed_trials'] == group['blocked_trials'] == 1
    assert group['initialized_models'] == 22
    assert group['completed_optimizer_updates'] == 113
    assert group['completed_training_examples'] == 1130
    assert group['elapsed_seconds_all_terminal_trials'] is None
    assert group['recorded_elapsed_seconds'] == 2
    assert result['total_project_compute'] is None


def test_development_and_final_costs_not_merged():
    result = summarize_costs([row(),row(phase='development',total_seconds_before_result_write=7)])
    assert len(result['groups']) == 2
    assert [g['recorded_elapsed_seconds'] for g in result['groups']] == [2,7]


@pytest.mark.parametrize('changes', [{'completed_optimizer_updates': -1},
                                    {'completed_training_examples': True},
                                    {'elapsed_with_io': float('nan')}, {'status': 'running'}])
def test_invalid_costs_rejected(changes):
    with pytest.raises(ValueError):
        summarize_costs([row(**changes)])
