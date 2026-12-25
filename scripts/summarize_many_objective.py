"""Read-only audit and complete-roster summary of a frozen many-objective run.

Does not import the CUDA worker, execute training, or edit the run directory.
Incomplete groups never receive comparative means, including blocked groups.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TERMINAL = {'completed', 'algorithm_error', 'oom', 'invalid_output', 'infrastructure_error', 'timeout'}
METRICS = ('hv', 'igd_plus', 'g_min', 'g_median', 'g_max', 'nondominated_unique',
           'nondominated_fraction', 'outside_reference_count')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def key(row):
    return row['task'], row['method'], row['learning_rate'], row['seed']


def development_jobs(protocol):
    d = protocol['development']
    return list(itertools.product(d['tasks'], d['methods'], d['learning_rates'], d['seeds']))


def index_rows(rows, expected, phase, digest):
    indexed = {}
    for r in rows:
        k = key(r)
        require(k in expected and k not in indexed, 'Unexpected or duplicate run identity')
        require(r['phase'] == phase and r['protocol_sha256'] == digest, 'Mixed phase or protocol')
        require(r['status'] in TERMINAL, 'Unknown or nonterminal result status')
        if r['status'] == 'completed':
            require(all(np.isfinite(r['metrics'][m]) for m in ('hv', 'igd_plus')), 'Nonfinite metric')
            require(r['metrics']['hv'] >= 0 and r['metrics']['igd_plus'] >= 0, 'Negative metric')
        indexed[k] = r
    return indexed


def independent_selection(rows, protocol, digest):
    """Rebuild selection without calling the worker's select_rates."""
    expected = development_jobs(protocol)
    indexed = index_rows(rows, set(expected), 'development', digest)
    require(len(indexed) == len(expected), 'Incomplete development grid')
    dims = {t['id']: t['objectives'] for t in protocol['tasks']}
    d = protocol['development']
    selections = {}
    for method in d['methods']:
        selections[method] = {}
        for m in (3, 5):
            candidates = []
            for lr in d['learning_rates']:
                group = [indexed[k] for k in expected if k[1] == method and k[2] == lr and dims[k[0]] == m]
                require(len(group) == 6, 'Selection requires six task/seed trials per candidate')
                item = dict(learning_rate=lr, completed=sum(r['status'] == 'completed' for r in group), planned=6)
                if item['completed'] == 6:
                    item.update(mean_hv=float(np.mean([r['metrics']['hv'] for r in group])),
                                mean_igd_plus=float(np.mean([r['metrics']['igd_plus'] for r in group])))
                candidates.append(item)
            eligible = [c for c in candidates if c['completed'] == 6]
            choice = dict(status='development_failed', learning_rate=None, candidates=candidates)
            if eligible:
                best_hv = max(c['mean_hv'] for c in eligible)
                tied = [c for c in eligible if best_hv-c['mean_hv'] <= 1e-12]
                winner = sorted(tied, key=lambda c: (c['mean_igd_plus'], c['learning_rate']))[0]
                choice.update(status='selected', learning_rate=winner['learning_rate'])
            selections[method][str(m)] = choice
    return dict(protocol_sha256=digest, selections=selections)


def final_plan(protocol, selection):
    dims = {t['id']: t['objectives'] for t in protocol['tasks']}
    jobs, blocked = [], []
    for task, method, seed in itertools.product(protocol['evaluation']['tasks'],
            [m['id'] for m in protocol['methods']], protocol['evaluation']['seeds']):
        choice = None if method == 'nsga2' else selection['selections'][method][str(dims[task])]
        if choice is not None and choice['status'] != 'selected':
            blocked.append(dict(task=task, method=method, seed=seed, status='not_run_development_failed'))
        else:
            jobs.append((task, method, None if choice is None else choice['learning_rate'], seed))
    require(len(jobs)+len(blocked) == protocol['evaluation']['expected_slots'], 'Incorrect final roster')
    require(len(set(jobs)) == len(jobs), 'Duplicate planned final identity')
    return jobs, blocked


def aggregate(rows, protocol, digest, selection=None):
    if selection is None:
        require(not rows, 'Evaluation before verified selection')
        indexed, blocked = {}, []
    else:
        jobs, blocked = final_plan(protocol, selection)
        indexed = index_rows(rows, set(jobs), 'evaluation', digest)
    blocked_keys = {(r['task'], r['method'], r['seed']) for r in blocked}
    groups, slots = [], []
    for task, method in itertools.product(protocol['evaluation']['tasks'], [m['id'] for m in protocol['methods']]):
        present = [r for r in indexed.values() if r['task'] == task and r['method'] == method]
        by_seed = {r['seed']: r for r in present}
        statuses = Counter()
        for seed in protocol['evaluation']['seeds']:
            r = by_seed.get(seed)
            status = r['status'] if r else ('not_run_development_failed' if (task, method, seed) in blocked_keys else 'missing')
            statuses[status] += 1
            slots.append(dict(task=task, method=method, seed=seed, status=status,
                              learning_rate=r['learning_rate'] if r else None,
                              metrics=r.get('metrics') if r else None, error=r.get('error') if r else None))
        complete = statuses['completed'] == len(protocol['evaluation']['seeds'])
        stats = None
        if complete:
            stats = {}
            for metric in METRICS:
                values = [r['metrics'][metric] for r in present]
                require(all(np.isfinite(values)), 'Nonfinite summary metric')
                stats[metric] = dict(mean=statistics.mean(values), sample_std=statistics.stdev(values))
        groups.append(dict(task=task, method=method, planned=len(protocol['evaluation']['seeds']),
                           completed=statuses['completed'], failed=sum(statuses[s] for s in TERMINAL-{'completed'}),
                           blocked=statuses['not_run_development_failed'], missing=statuses['missing'],
                           comparison_eligible=complete, statistics=stats, statuses=dict(statuses)))
    return dict(groups=groups, slots=slots, full_comparison_ready=all(g['comparison_eligible'] for g in groups))


def confined(root, name):
    path = (root/name).resolve()
    require(path.is_relative_to(root.resolve()), 'Artifact path escapes run root')
    return path


def audit_record(folder, row, task, protocol, reference):
    from pymoo.problems import get_problem
    from pymoo.indicators.hv import HV
    from scripts.audit_cost_events import verify_costs
    artifacts = row['artifacts']
    require(set(artifacts) == {p.name for p in folder.iterdir() if p.is_file()}-{'result.json'}, 'Artifact inventory mismatch')
    for name, digest in artifacts.items():
        require(sha(confined(folder, name)) == digest, 'Result artifact changed')
    started = read(folder/'started.json')
    require(all(row.get(k) == v for k,v in started.items() if k != 'status'), 'Started/result identity mismatch')
    size, steps = protocol['budget']['particles'], protocol['budget']['gradient_updates']
    require(row['dtype'] == 'float64' and row['requested_objective_points'] == size*(steps+1), 'Wrong dtype or budget')
    require(row['device'] == ('cpu' if row['method']=='nsga2' else 'cuda'), 'Wrong execution device')
    if row['status'] != 'completed':
        return len(artifacts)
    with np.load(folder/'raw-endpoint.npz', allow_pickle=False) as a:
        x, y = a['x'], a['y']
        initial = np.random.default_rng(row['seed']).uniform(.05, .95, (size, task['variables']))
        np.testing.assert_array_equal(a['initial_x'], initial)
        require(x.shape == initial.shape and y.shape == (size, task['objectives']), 'Wrong endpoint shape')
        require(x.dtype == np.float64 and y.dtype == np.float64, 'Wrong endpoint precision')
        require(np.isfinite(x).all() and np.isfinite(y).all() and ((x >= 0)&(x <= 1)).all(), 'Invalid endpoint')
        oracle = get_problem(task['problem'], n_var=task['variables'], n_obj=task['objectives'])
        np.testing.assert_allclose(y, oracle.evaluate(x), rtol=2e-8, atol=2e-9)
    # Pairwise dominance and direct IGD+ avoid worker metric helpers.
    dominated = np.any(np.all(y[:,None] <= y[None,:], axis=2)&np.any(y[:,None] < y[None,:], axis=2), axis=0)
    front = np.unique(y[~dominated], axis=0)
    distances = [np.linalg.norm(np.maximum(front[None]-chunk[:,None], 0), axis=2).min(1)
                 for chunk in np.array_split(reference, max(1, (len(reference)+255)//256))]
    tail = x[:, task['objectives']-1:]-.5
    g = (tail**2).sum(1)
    if task['problem'] in ('dtlz1','dtlz3'):
        g = 100*(tail**2 + 2*np.sin(10*np.pi*tail)**2).sum(1)
    metrics = dict(hv=float(HV(ref_point=np.array(task['hv_reference']))(front)),
                   igd_plus=float(np.concatenate(distances).mean()), g_min=float(g.min()),
                   g_median=float(np.median(g)), g_max=float(g.max()), nondominated_unique=len(front),
                   nondominated_fraction=float((~dominated).mean()),
                   outside_reference_count=int(np.any(y >= task['hv_reference'],axis=1).sum()))
    for name, value in metrics.items():
        np.testing.assert_allclose(row['metrics'][name], value, rtol=1e-10, atol=1e-12, err_msg=name)
    if row['method'] != 'nsga2':
        require(row['completed_updates'] == row['requested_updates'] == steps and row['stop_reason']=='max_epochs', 'Wrong endpoint step')
        require(row['checkpoint_metrics'][f'checkpoint-{steps}'] == row['metrics'], 'Final metrics are not endpoint metrics')
        with np.load(folder/f'checkpoint-{steps}.npz') as a:
            np.testing.assert_array_equal(a['x'], x); np.testing.assert_array_equal(a['y'], y)
    else:
        require(row['requested_updates'] is None and row['completed_updates'] is None
                and row['stop_reason']=='objective_point_budget', 'Wrong evolutionary stopping contract')
    with np.load(folder/'trajectory.npz') as a:
        batches, flags = a['batch_rows'], a['batch_requires_grad']
        require(flags.shape == batches.shape and flags.dtype == np.bool_, 'Bad trajectory flags')
        require(len(a['evaluated_x']) == len(a['evaluated_y']) == int(batches.sum()), 'Trajectory count mismatch')
        gradient = int(batches[flags].sum())
        require(gradient == (0 if row['method']=='nsga2' else size*steps), 'Gradient point budget mismatch')
    with gzip.open(folder/'events.json.gz','rt',encoding='utf-8') as f:
        verify_costs(json.load(f), row['counts'], batches, expected_points=size*(steps+1), gradient_points=gradient)
    return len(artifacts)


def audit_run(root):
    root = Path(root).resolve()
    protocol = read(root/'protocol.json'); digest = sha(root/'protocol.json')
    manifest = read(root/'manifest.json')
    require(manifest.get('protocol.json') == digest, 'Protocol not bound to manifest')
    for name, value in manifest.items():
        require(sha(confined(root, name)) == value, 'Frozen source/reference changed')
    refs = {}
    for name, ref in protocol['reference_fronts'].items():
        require(sha(confined(root,ref['path'])) == ref['sha256'], 'Reference front changed')
        refs[name] = np.load(root/ref['path'], allow_pickle=False)
    tasks = {t['id']:t for t in protocol['tasks']}
    require(len(tasks) == len(protocol['tasks']), 'Duplicate task definition')
    require(len(set(development_jobs(protocol))) == len(development_jobs(protocol)), 'Duplicate development plan')
    for method in protocol['methods']:
        implementation = 'source/'+method['implementation'].split(':')[0]
        require(manifest.get(implementation) == method['implementation_sha256'], 'Implementation version binding mismatch')
    # Lists are atomic snapshots written by the runner; newer disk rows are not silently included.
    dev = read(root/'development-results.json') if (root/'development-results.json').exists() else []
    final = read(root/'evaluation-results.json') if (root/'evaluation-results.json').exists() else []
    index_rows(dev, set(development_jobs(protocol)), 'development', digest)
    selection = None
    if (root/'selection.json').exists():
        selection = independent_selection(dev, protocol, digest)
        require(read(root/'selection.json') == selection, 'Selection differs from independent development recomputation')
    require(not final or selection is not None, 'Final records without verified selection')
    jobs, blocked = final_plan(protocol, selection) if selection else ([], [])
    if (root/'evaluation-binding.json').exists():
        require(selection is not None, 'Binding without selection')
        binding = read(root/'evaluation-binding.json')
        require(binding == dict(selection_sha256=sha(root/'selection.json'), jobs=[list(j) for j in jobs], blocked=blocked), 'Selection binding/roster mismatch')
    else:
        require(not final, 'Final results lack selection binding')
    index_rows(final, set(jobs), 'evaluation', digest)
    evidence = {}; artifact_count = 0; unindexed = []
    for phase, rows, plan in [('development',dev,development_jobs(protocol)), ('evaluation',final,jobs)]:
        positions = {k:i for i,k in enumerate(plan)}
        for row in rows:
            task, method, lr, seed = key(row)
            folder = root/phase/f'{positions[key(row)]:04d}-{task}-{method}-lr{lr}-s{seed}'
            require(read(folder/'result.json') == row, 'Aggregate/result record mismatch')
            artifact_count += audit_record(folder,row,tasks[task],protocol,refs[tasks[task]['reference_key']])
            evidence[(folder.relative_to(root)/'result.json').as_posix()] = sha(folder/'result.json')
        disk = {p.relative_to(root).as_posix() for p in (root/phase).glob('*/result.json')}
        captured = {k for k in evidence if k.startswith(phase+'/')}
        # A newly completed row may precede the runner's aggregate update. Report it explicitly.
        extras = disk-captured
        require(len(extras) <= 1 and not (root/'final-slots.json').exists(), 'Unexpected extra result records') if extras else None
        if extras:
            expected_next = len(rows)
            require(expected_next < len(plan), 'Extra result beyond planned roster')
            task, method, lr, seed = plan[expected_next]
            require(extras == {f'{phase}/{expected_next:04d}-{task}-{method}-lr{lr}-s{seed}/result.json'}, 'Unexpected unindexed result')
            unindexed.extend(sorted(extras))
    summary = aggregate(final, protocol, digest, selection)
    if (root/'final-slots.json').exists():
        require(read(root/'final-slots.json') == final+blocked, 'Final slots differ from recorded and blocked roster')
        require(len(final)+len(blocked) == protocol['evaluation']['expected_slots'], 'Final slots incomplete')
    return dict(checked_at=datetime.now(timezone.utc).isoformat(), run_root=str(root),
                protocol_sha256=digest, manifest_sha256=sha(root/'manifest.json'),
                frozen_files_verified=len(manifest), artifact_hashes_verified=artifact_count,
                result_hashes=evidence, development_recorded=len(dev), development_planned=len(development_jobs(protocol)),
                unindexed_new_results=unindexed,
                selection_verified=selection is not None, final_recorded=len(final),
                final_planned=protocol['evaluation']['expected_slots'], wall_clock_comparison=False,
                audit_scope='Frozen files, identities, endpoints, metrics and saved cost events; not training replay or full trajectory objective recomputation',
                **summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    require(not args.output.resolve().is_relative_to(args.run_root.resolve()), 'Output must be outside the active run')
    require(not args.output.exists(), 'Use a fresh output directory; preserve previous audits')
    result = audit_run(args.run_root)
    args.output.mkdir(parents=True)
    (args.output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    columns = ['task','method','planned','completed','failed','blocked','missing','comparison_eligible']
    columns += [f'{m}_{s}' for m in METRICS for s in ('mean','sample_std')]
    with (args.output/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        for group in result['groups']:
            row = {k:group[k] for k in columns if k in group}
            if group['statistics']:
                row.update({f'{m}_{s}':v for m,stats in group['statistics'].items() for s,v in stats.items()})
            writer.writerow(row)
    print(json.dumps({k:v for k,v in result.items() if k not in ('groups','slots','result_hashes')},indent=2))


if __name__ == '__main__':
    main()
