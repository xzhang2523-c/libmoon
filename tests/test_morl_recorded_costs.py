"""Known tails are carried once; unknown phases are not relabelled as zero."""
import copy
import importlib.util
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[1] / 'scripts/morl_recorded_costs.py'
spec = importlib.util.spec_from_file_location('morl_recorded_costs', path)
costs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(costs)


@pytest.mark.parametrize('training,evaluation,tail,total', [
    (5242880, 28879, 33000, 5333638),
    (7340032, 64562, 59000, 7528156),
])
def test_existing_capql_aggregate_includes_known_tail_once(training, evaluation, tail, total):
    ledger = dict(training_interactions=training, selection_interactions=0,
        final_evaluation_interactions=evaluation, new_independent_replay_interactions=evaluation,
        observed_discarded_training_interactions_lower_bound=tail,
        all_recorded_interactions_lower_bound=total)
    before = copy.deepcopy(ledger)
    assert costs.recorded_interaction_lower_bound(ledger, latest_discarded_tail=tail) == total
    assert ledger == before


def test_recorded_aggregate_does_not_add_recovery_or_tail_again():
    assert costs.recorded_interaction_lower_bound(
        {'all_recorded_interactions': 20, 'all_recorded_interactions_lower_bound': 23},
        recovery_interactions=4, latest_discarded_tail=3) == 23


def test_partial_components_keep_unknowns_and_choose_one_replay_alias():
    ledger = dict(training_interactions=10, selection_interactions=None,
                  final_evaluation_interactions=2, independent_replay_interactions=2,
                  new_independent_replay_interactions=2)
    before = copy.deepcopy(ledger)
    assert costs.recorded_interaction_lower_bound(ledger, recovery_interactions=1,
                                                latest_discarded_tail=3) == 18
    assert ledger == before and ledger['selection_interactions'] is None


def test_wholly_unknown_ledger_is_not_zero():
    assert costs.recorded_interaction_lower_bound({'training_interactions': None}) is None


def test_ledger_tail_is_not_added_a_second_time_as_latest_tail():
    assert costs.recorded_interaction_lower_bound(
        {'training_interactions': 10, 'observed_discarded_training_interactions_lower_bound': 3},
        latest_discarded_tail=3) == 13
