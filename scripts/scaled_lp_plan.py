"""Pure planning rules for an explicit affected-method re-evaluation."""
import itertools


def method_roster(protocol):
    methods = [m['id'] for m in protocol['methods']]
    if (not methods or len(methods) != len(set(methods))
            or not set(methods) <= {'epo', 'pmgda'}
            or protocol['development']['methods'] != methods):
        raise ValueError('Wrong method roster')
    return methods


def calibration_jobs(protocol):
    methods = method_roster(protocol)
    expected = [(f'dtlz2-m{m}', method, .003, 900)
                for m in (3, 5) for method in methods]
    declared = protocol.get('calibration')
    if declared is None:
        return expected  # Preserve the historical protocols' implicit plan.
    jobs = [tuple(job) for job in declared['jobs']]
    if (jobs != expected or declared['gradient_updates'] != 20
            or declared['expected_runs'] != len(expected)):
        raise ValueError('Calibration plan mismatch')
    return jobs


def plan_counts(protocol):
    methods = method_roster(protocol)
    d, e = protocol['development'], protocol['evaluation']
    development = list(itertools.product(d['tasks'], methods, d['learning_rates'], d['seeds']))
    formal = list(itertools.product(e['tasks'], methods, e['seeds']))
    if len(development) != len(set(development)) or len(formal) != len(set(formal)):
        raise ValueError('Duplicate planned position')
    if d['expected_runs'] != len(development) or e['expected_slots'] != len(formal):
        raise ValueError('Declared phase counts disagree with the method plan')
    return dict(calibration=len(calibration_jobs(protocol)),
                development=len(development), evaluation=len(formal))
