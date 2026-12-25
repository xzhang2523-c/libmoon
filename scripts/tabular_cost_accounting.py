"""Accounting from verified terminal records; elapsed time is not a speed ranking."""
import math


def summarize_costs(records):
    groups = {}
    for record in records:
        key = (record['phase'], record['dataset'], record['scheme'])
        group = groups.setdefault(key, dict(phase=key[0], dataset=key[1], scheme=key[2],
            recorded_trials=0, completed_trials=0, failed_trials=0, blocked_trials=0,
            initialized_models=0, completed_optimizer_updates=0,
            completed_training_examples=0, recorded_elapsed_seconds=0., elapsed_records=0))
        group['recorded_trials'] += 1
        status = record['status']
        if status == 'development_failed':
            group['blocked_trials'] += 1
            continue
        if status not in {'completed', 'nonfinite', 'algorithm_error'}:
            raise ValueError('Only terminal cost records supported')
        group['completed_trials' if status == 'completed' else 'failed_trials'] += 1
        for source, target in [('model_count', 'initialized_models'),
                               ('completed_optimizer_updates', 'completed_optimizer_updates'),
                               ('completed_training_examples', 'completed_training_examples')]:
            value = record[source]
            if type(value) is not int or value < 0:
                raise ValueError('Nonnegative integer cost counts required')
            group[target] += value
        elapsed = record.get('total_seconds_before_result_write') if key[0] == 'development' else record.get('elapsed_with_io')
        if elapsed is not None:
            if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError('Invalid elapsed time')
            group['recorded_elapsed_seconds'] += elapsed
            group['elapsed_records'] += 1
    for group in groups.values():
        attempted = group['completed_trials'] + group['failed_trials']
        group['elapsed_seconds_all_terminal_trials'] = (
            group['recorded_elapsed_seconds'] if group['elapsed_records'] == attempted else None)
    return dict(groups=list(groups.values()), isolated_speed_evidence=False,
        scope='Original terminal training counts only; failed terminal work included. '
              'Full audit replay, test inference and interrupted attempts are additional work, not included in these counts. '
              'Elapsed records include I/O (and validation for development); missing elapsed time stays unknown. '
              'Model count counts all initialized models, even when a trial fails before training all models.',
        audit_and_test_compute_total=None, interrupted_compute_total=None,
        total_project_compute=None)
