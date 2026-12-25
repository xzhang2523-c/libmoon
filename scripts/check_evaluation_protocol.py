"""Validate a planned evaluation and enumerate jobs; never execute experiments.

This design checker is deliberately not a launch/freeze authority. Its report
keeps execution_ready false even when the structural checks pass.
"""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(values, name):
    require(bool(values) and len(values) == len(set(values)), f'{name}: expected unique nonempty values')


def seeds(section, historical):
    dev, evaluation = section['development_seeds'], section['evaluation_seeds']
    for values in (dev, evaluation):
        unique(values, 'seeds')
        require(all(type(n) is int and 0 <= n < 2**32 for n in values), 'Invalid seed')
    require(not set(dev) & set(evaluation), 'Development/evaluation seeds overlap')
    require(not (set(dev) | set(evaluation)) & set(historical), 'Historical development seeds reused')


def positive(values, name):
    require(all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in values), f'{name}: expected positive finite values')


def validate(config):
    require(config['schema_version'] == 1 and config['status'] == 'designed_not_frozen', 'Only planned schema 1 is supported')
    require(config['document'] == 'EVALUATION_PROTOCOL.md', 'Unexpected protocol document')
    s, t, r = (config[k] for k in ('synthetic', 'tabular', 'resources'))
    for section in (s, t):
        seeds(section, config['historical_development_seeds'])
        unique(section['learning_rates'], 'learning rates')
        positive(section['learning_rates'], 'learning rates')
    require(s['device'] == t['device'] == r['device'] == 'cuda', 'GPU workloads must explicitly request cuda')
    require(s['dtype'] == r['dtype'] == 'float64' and t['dtype'] == 'float32', 'Unexpected dtype')
    for key in ('particles', 'updates', 'front_samples'):
        require(type(s[key]) is int and s[key] >= 2, f'Invalid {key}')
    require(s['step_tolerance'] is None and s['objective_transform'] == 'none', 'Fixed updates and raw objective units required')
    require(s['budget_label'] == 'equal_objective_point_evaluations_not_equal_compute', 'Do not equate evaluation counts with compute')
    for key in ('preference_margin', 'initialization_margin'):
        require(type(s[key]) in (int, float) and 0 < s[key] < .5, f'Invalid {key}')
    meanings = dict(ls='scalarization_weights', tche='scalarization_weights', mgda='none', epo='positive_target_ray', pmgda='positive_target_ray')
    unique([m['id'] for m in s['methods']], 'methods')
    require(set(m['id'] for m in s['methods']) == set(meanings), 'Expected five planned library methods')
    for method in s['methods']:
        require(method['preference_meaning'] == meanings[method['id']], 'Preference semantics mismatch')
    for phase in ('development_tasks', 'evaluation_tasks'):
        unique([x['id'] for x in s[phase]], phase)
        for task in s[phase]:
            require(task['name'] in ('ZDT1', 'ZDT2', 'VLMOP2', 'DTLZ2'), 'Task needs a new domain/reference-front protocol')
            require(type(task['n_var']) is int and task['n_var'] >= 2 and task['n_obj'] == 2, 'Only two-objective tasks are designed')
            require(task['hv_ref'] == [1.1, 1.1], 'Reference point must be fixed before evaluation')
    require(s['nsga2']['population'] == s['nsga2']['offspring'] == s['particles'], 'Population budgets differ')
    require(s['nsga2']['device'] == 'cpu' and s['nsga2']['output'] == 'final_population', 'NSGA-II backend/output contract mismatch')
    require(t['selection_split'] == 'val' and t['split']['fit_preprocessor_on'] == 'train', 'Test leakage in selection/preprocessing')
    require(t['split']['fractions'] == [.7, .1, .2] and t['split']['random_state'] == 1, 'Split differs from specified fixed partition')
    require(t['prediction_threshold'] == .5 and t['selection_hv_ref'] == [1., 1.], 'Threshold/reference must be prespecified')
    prefs = t['preference_first_coordinates']
    unique(prefs, 'tabular preferences')
    require(all(type(p) in (int, float) and 0 < p < 1 for p in prefs), 'Invalid tabular preference')
    require(t['schemes'] == ['preference_conditioned', 'independent_fixed_preference_bank'], 'Unsupported training schemes')
    unique([d['id'] for d in t['datasets']], 'datasets')
    for data in t['datasets']:
        require(data['id'] in ('adult', 'credit'), 'Additional datasets need their own protocol')
        require(len(data['sha256']) == 64 and all(c in '0123456789abcdef' for c in data['sha256']), 'Invalid data SHA256')
    require(config['statistics']['unit'] == 'seed' and config['statistics']['incomplete_group_quality'] is None, 'Incomplete groups cannot receive main quality aggregates')
    require(set(config['pending_execution_requirements']) == {'runner', 'timing', 'external', 'tabular', 'data', 'analysis', 'freeze'}, 'Design checker cannot clear execution requirements')
    positive(r['dimensions'] + r['particles'] + [r['updates'], r['timing_repeats']], 'resource workload')
    require(all(type(x) is int for x in r['dimensions'] + r['particles'] + [r['updates'], r['timing_repeats']]), 'Resource counts must be integers')


def compile_plan(config):
    validate(config)
    s, t, r = (config[k] for k in ('synthetic', 'tabular', 'resources'))
    jobs = []
    protocol_digest = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    def add(phase, **fields):
        # Stable under JSON object key reordering; binds every job to its inputs.
        identity = json.dumps(dict(protocol_digest=protocol_digest, phase=phase, **fields), sort_keys=True, separators=(',', ':'))
        jobs.append(dict(run_id=phase+'-'+hashlib.sha256(identity.encode()).hexdigest()[:20], phase=phase, **fields))
    for task, method, seed, lr in itertools.product(s['development_tasks'], s['methods'], s['development_seeds'], s['learning_rates']):
        add('synthetic_development', task=task['id'], method=method['id'], seed=seed, learning_rate=lr)
    for task, method, seed in itertools.product(s['evaluation_tasks'], [m['id'] for m in s['methods']] + ['nsga2'], s['evaluation_seeds']):
        add('synthetic_evaluation', task=task['id'], method=method, seed=seed,
            learning_rate=None, configuration_resolution='fixed_nsga2' if method == 'nsga2' else 'pending_development_selection')
    for phase in ('development', 'evaluation'):
        rates = t['learning_rates'] if phase == 'development' else [None]
        for data, scheme, seed, lr in itertools.product(t['datasets'], t['schemes'], t[phase+'_seeds'], rates):
            prefs = [None] if scheme == 'preference_conditioned' else t['preference_first_coordinates']
            for pref in prefs:
                add('tabular_'+phase, dataset=data['id'], scheme=scheme, seed=seed, learning_rate=lr,
                    fixed_preference_first_coordinate=pref, epochs=t['max_development_epochs'] if phase == 'development' else None)
    for mode, dimension, particles, method, repeat in itertools.product(r['modes'], r['dimensions'], r['particles'], r['methods'], range(r['timing_repeats'])):
        add('resource_timing', mode=mode, n_var=dimension, particles=particles, method=method, repeat=repeat, seed=r['seed'])
    unique([j['run_id'] for j in jobs], 'run IDs')
    return dict(protocol_id=config['protocol_id'], structural_validation='passed', execution_ready=False,
        planned_jobs=dict(Counter(j['phase'] for j in jobs)),
        expected_synthetic_point_evaluations=s['particles']*(s['updates']+1),
        pending_execution_requirements=config['pending_execution_requirements'],
        manifest_scope='S and T training jobs plus R API timing; excludes independent correctness tests, TorchJD adapter checks, calibration, analysis and retries',
        jobs=jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1]/'docs/evaluation_protocol.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    payload = args.config.read_bytes()
    config = json.loads(payload.decode('utf-8-sig'))
    report = compile_plan(config)
    report['config_sha256'] = hashlib.sha256(payload).hexdigest()
    report['document_sha256'] = hashlib.sha256((args.config.parent/config['document']).read_bytes()).hexdigest()
    report['checker_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'jobs'}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
