"""Reduce saved MORL ledgers without inventing unknown interaction costs."""


def recorded_interaction_lower_bound(ledger, *, recovery_interactions=None, latest_discarded_tail=None):
    """Prefer an existing aggregate; otherwise sum the known, distinct phases.

    A recorded aggregate already owns its tails and controls. Adding those
    components again would double count them. Unknown phase values stay in the
    caller's ledger; the returned scalar is a lower bound, not a complete cost.
    """
    aggregates = [ledger.get(key) for key in
                  ('all_recorded_interactions', 'all_recorded_interactions_lower_bound')]
    aggregates = [value for value in aggregates if value is not None]
    if aggregates:
        return max(aggregates)
    replay = ledger.get('independent_replay_interactions')
    if replay is None:
        replay = ledger.get('new_independent_replay_interactions')
    phases = [ledger.get(key) for key in ('training_interactions', 'selection_interactions',
              'final_evaluation_interactions', 'prior_independent_intermediate_interactions')]
    phases.append(replay)
    tail = ledger.get('observed_discarded_training_interactions_lower_bound')
    if tail is None:
        tail = latest_discarded_tail
    phases.extend([recovery_interactions, tail])
    known = [value for value in phases if value is not None]
    return sum(known) if known else None
