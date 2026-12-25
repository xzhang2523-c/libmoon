"""Read-only audit of finalized repair outcomes, including partial queue snapshots.

No optimization is rerun. Missing jobs stay pending; algorithm failures stay failures.
Metric recomputation uses the frozen worker, while objectives use pymoo's oracle.
"""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from pymoo.problems import get_problem


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(actual, expected):
    """Compare every nested metric, including boolean masks and scalar metadata."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), 'Metric keys differ')
        for key in expected:
            compare(actual[key], expected[key])
    elif isinstance(expected, (float, list)):
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
    else:
        require(actual == expected, 'Metric metadata differs')


def array_difference(off, on):
    require(off.shape == on.shape and off.size > 0, 'Paired array shapes differ or are empty')
    require(np.isfinite(off).all() and np.isfinite(on).all(), 'Nonfinite paired array')
    delta = on-off
    return dict(exactly_equal=bool(np.array_equal(off, on)),
                max_absolute_difference=float(np.max(np.abs(delta))),
                root_mean_square_difference=float(np.sqrt(np.mean(delta*delta))))


def control_pairs(root, jobs, rows):
    """Describe paired changes, without imposing an undeclared quality threshold."""
    completed = {r['name']: r for r in rows}
    pairs = []
    for off in jobs:
        if off['role'] != 'control' or off['lp_scaling']:
            continue
        matches = [j for j in jobs if j['role'] == 'control' and j['lp_scaling']
                   and all(j[k] == off[k] for k in ('task', 'method', 'seed', 'learning_rate'))]
        require(len(matches) == 1, 'Each control needs one matched scaling-on job')
        on = matches[0]
        pair = dict(off=off['name'], on=on['name'], status='pending')
        a, b = completed.get(off['name']), completed.get(on['name'])
        if a is not None and b is not None:
            pair['run_statuses'] = [a['status'], b['status']]
            pair['status'] = 'incomplete_pair'
            if a['status'] == b['status'] == 'completed':
                pair['status'] = 'compared'
                with np.load(root/'runs'/off['name']/'trajectory.npz') as x, np.load(
                        root/'runs'/on['name']/'trajectory.npz') as y:
                    pair['trajectory'] = {k: array_difference(x[k], y[k])
                                          for k in ('evaluated_x', 'evaluated_y')}
                with np.load(root/'runs'/off['name']/'raw-endpoint.npz') as x, np.load(
                        root/'runs'/on['name']/'raw-endpoint.npz') as y:
                    pair['endpoint'] = {k: array_difference(x[k], y[k]) for k in ('x', 'y')}
                pair['on_minus_off'] = {k: b[k]-a[k] for k in ('hv', 'igd_plus')}
        pairs.append(pair)
    return pairs


def audit(root):
    root = Path(root).resolve()
    manifest = json.loads((root/'manifest.json').read_text())
    for name, expected in manifest.items():
        require(sha(root/name) == expected, f'Frozen input changed: {name}')
    study = json.loads((root/'study.json').read_text())
    original = Path(study['original_root'])
    for name, expected in study['original_identity'].items():
        require(sha(original/name) == expected, f'Original evidence changed: {name}')
    # CLI executes in a fresh process so these imports resolve to the verified snapshot.
    sys.path.insert(0, str(root/'source'))
    from scripts.many_objective_worker import quality
    from scripts.audit_cost_events import verify_costs
    import scripts.many_objective_worker as worker
    require(Path(worker.__file__).resolve() == root/'source/scripts/many_objective_worker.py',
            'Worker must come from the frozen source')
    protocol = json.loads((root/'protocol.json').read_text())
    data = (root/'outcomes.json').read_bytes() if (root/'outcomes.json').exists() else b'[]'
    outcomes = json.loads(data)
    require(len(outcomes) <= len(study['jobs']), 'Extra outcomes')
    size = protocol['budget']['particles']
    steps = protocol['budget']['gradient_updates']
    rows = []
    checked_hashes = len(manifest) + len(study['original_identity'])
    for index, outcome in enumerate(outcomes):
        job = study['jobs'][index]
        require(outcome['job'] == job, 'Outcome roster/order changed')
        folder = root/'runs'/job['name']
        require(sha(folder/'result.json') == outcome['result_sha256'], 'Result hash mismatch')
        result = json.loads((folder/'result.json').read_text())
        require(result['status'] == outcome['status'], 'Outcome status mismatch')
        for key in ('task', 'method', 'seed', 'learning_rate', 'lp_scaling'):
            require(result[key] == job[key], f'Job identity mismatch: {key}')
        require(result['protocol_sha256'] == sha(root/'protocol.json'), 'Protocol mismatch')
        require(result['requested_updates'] == steps, 'Requested update budget changed')
        require(result['requested_objective_points'] == size*(steps+1), 'Requested points changed')
        for name, expected in result['artifacts'].items():
            require(sha(folder/name) == expected, f'Artifact changed: {job["name"]}/{name}')
        checked_hashes += 1 + len(result['artifacts'])
        with np.load(folder/'initial.npz') as initial, np.load(
                original/job['original_folder']/'initial.npz') as old:
            for key in ('x', 'preferences'):
                np.testing.assert_array_equal(initial[key], old[key])
            initial_x, preferences = initial['x'], initial['preferences']
        row = dict(name=job['name'], role=job['role'], status=result['status'],
                   lp_scaling=job['lp_scaling'], seconds=result['seconds'],
                   original_status=job['original_status'])
        if result['status'] != 'completed':
            row['error'] = result.get('error')
            row['audit_scope'] = 'identity_and_artifacts_only'
            rows.append(row)
            continue
        require(outcome['exit_code'] == 0, 'Completed result has failed process exit')
        require(result['completed_updates'] == steps, 'Incomplete updates')
        require(result['stop_reason'] == 'max_epochs', 'Unexpected stop reason')
        task = next(t for t in protocol['tasks'] if t['id'] == job['task'])
        oracle = get_problem(task['problem'], n_var=task['variables'], n_obj=task['objectives'])
        reference = np.load(root/protocol['reference_fronts'][task['reference_key']]['path'])
        with np.load(folder/'trajectory.npz') as trajectory:
            x, y = trajectory['evaluated_x'], trajectory['evaluated_y']
            require(x.shape == (size*(steps+1), task['variables']), 'Trajectory shape mismatch')
            require(y.shape == (len(x), task['objectives']), 'Objective shape mismatch')
            require(np.isfinite(x).all() and np.isfinite(y).all(), 'Nonfinite trajectory')
            require(((x >= 0) & (x <= 1)).all(), 'Trajectory outside bounds')
            np.testing.assert_array_equal(x[:size], initial_x)
            np.testing.assert_allclose(y, oracle.evaluate(x), rtol=2e-8, atol=2e-9)
            flags = trajectory['batch_requires_grad']
            batches = trajectory['batch_rows']
            require(flags.dtype == bool and flags.shape == batches.shape, 'Invalid batch flags')
            require(int(batches[flags].sum()) == size*steps, 'Gradient point count mismatch')
            with gzip.open(folder/'events.json.gz', 'rt', encoding='utf-8') as stream:
                verify_costs(json.load(stream), result['counts'], batches,
                             expected_points=len(x), gradient_points=size*steps)
            with np.load(folder/'raw-endpoint.npz') as endpoint:
                np.testing.assert_array_equal(endpoint['x'], x[-size:])
                np.testing.assert_array_equal(endpoint['y'], y[-size:])
                compare(quality(endpoint['x'], endpoint['y'], task, reference,
                                job['method'], preferences), result['metrics'])
        for name, metrics in result['checkpoint_metrics'].items():
            with np.load(folder/(name+'.npz')) as checkpoint:
                np.testing.assert_allclose(checkpoint['y'], oracle.evaluate(checkpoint['x']),
                                           rtol=2e-8, atol=2e-9)
                compare(quality(checkpoint['x'], checkpoint['y'], task, reference,
                                job['method'], preferences), metrics)
        row.update(updates=steps, objective_points=len(x), hv=result['metrics']['hv'],
                   igd_plus=result['metrics']['igd_plus'],
                   algorithm_diagnostics=result['algorithm_diagnostics'],
                   audit_scope='full_saved_trajectory_oracle_costs_and_metrics')
        rows.append(row)
    return dict(created_at=datetime.now(timezone.utc).isoformat(),
                status='complete_snapshot' if len(rows) == len(study['jobs']) else 'partial_snapshot',
                finalized=len(rows), planned=len(study['jobs']), checked_hashes=checked_hashes,
                outcomes_sha256=hashlib.sha256(data).hexdigest(),
                audit_script_sha256=sha(__file__), manifest_sha256=sha(root/'manifest.json'),
                pending=[job['name'] for job in study['jobs'][len(rows):]], rows=rows,
                control_pairs=control_pairs(root, study['jobs'], rows),
                lp_evidence_scope='Runtime validator and saved diagnostics; raw per-step LP matrices '
                                  'are not archived, so this audit does not re-solve those LPs.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'Choose a new output path; preserve previous audits')
    report = audit(args.run_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({k: report[k] for k in ('status', 'finalized', 'planned', 'checked_hashes')}))


if __name__ == '__main__':
    main()
