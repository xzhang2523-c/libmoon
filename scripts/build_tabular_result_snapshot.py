"""Export saved test metrics with strict eligibility; never run training/inference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_tabular_validation import _equal, hypervolume, recompute
from scripts.tabular_final_statistics import summarize


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(run, output):
    if output.exists():
        raise FileExistsError('Preserve previous snapshots; choose a new output directory')
    protocol = read(run/'protocol.json')
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    freeze = read(run/'freeze.json')
    assert sha(run/'protocol.json') == freeze['protocol_sha256']
    assert sha(run/'source.zip') == freeze['source_zip_sha256']
    plan = protocol['plan']; config = plan['config']
    session = run/'sessions/manual-continue-20260928'
    queue = read(session/'queue-summary.json')
    recorded = {r['job_id']: r['result_sha256'] for r in queue['fully_audited']}
    evidence = {}; rows = []; eligible = []; preference_rows = []

    def bind(path, expected=None):
        value = sha(path)
        if expected is not None:
            assert value == expected, str(path)
        evidence[path.relative_to(run).as_posix()] = value

    bind(run/'protocol.json'); bind(run/'source.zip'); bind(session/'queue-summary.json')
    roster = {(j['dataset'], j['scheme'], j['seed']) for j in plan['jobs']}
    assert len(roster) == len(plan['jobs']) == 20
    assert roster == {(d['id'], m, s) for d in config['datasets'] for m in config['schemes']
                      for s in config['evaluation_seeds']}
    for job in plan['jobs']:
        folder = run/'runs'/job['job_id']
        binding = read(folder/'started.json')
        assert binding['job_id'] == job['job_id'] and binding['protocol_digest'] == digest
        bind(folder/'started.json')
        completed = (folder/'result.json').exists()
        if completed:
            result = read(folder/'result.json')
            bind(folder/'result.json', recorded[job['job_id']])
            assert result['status'] == 'completed' and result['protocol_digest'] == digest
            for name in ('started.json', 'training/result.json', 'training-audit.json',
                         'test-audit.json', 'cpu-test-replay.json', 'test/COMPLETE.json'):
                bind(folder/name, result['artifacts'][name])
            assert read(folder/'cpu-test-replay.json')['checkpoint_predictions'] == 'portable_tolerance'
        else:
            pending_path = session/'pending'/f"{job['job_id']}.json"
            pending = read(pending_path); bind(pending_path)
            assert pending['status'] == 'pending_portability_audit'
            assert pending['eligible_for_final_comparison'] is False
            assert pending['protocol_digest'] == digest and job['job_id'] not in recorded
            for name, wanted in pending['evidence_sha256'].items():
                bind(folder/name, wanted)
        training = read(folder/'training/result.json')
        assert training['status'] == 'completed' and training['completed_epochs'] == job['epochs']
        assert training['job_id'] == job['job_id'] and training['protocol_digest'] == digest
        assert read(folder/'training-audit.json')['audit']['full_trajectory_verified'] is True
        assert read(folder/'test-audit.json')['checkpoint_predictions'] == 'exact'
        marker = read(folder/'test/COMPLETE.json')
        assert marker['protocol_digest'] == digest and marker['used_for_selection'] is False
        assert marker['training']['seed'] == job['seed']
        assert marker['training']['scheme'] == job['scheme']
        assert marker['training']['epoch_completed'] == job['epochs']
        assert marker['training']['learning_rate'] == job['learning_rate']
        for name, wanted in marker['artifact_sha256'].items():
            bind(folder/'test'/name, wanted)
        checkpoint = folder/'training'/f"epoch-{job['epochs']:03d}"/'checkpoint'
        for name, wanted in marker['checkpoint_sha256'].items():
            bind(checkpoint/name, wanted)
        metrics = read(folder/'test/test-metrics.json')
        with np.load(folder/'test/test.npz', allow_pickle=False) as arrays:
            prefs = np.asarray([[p, 1-p] for p in config['preference_first_coordinates']], dtype=np.float32)
            assert np.array_equal(arrays['preferences'], prefs)
            logits = arrays['logits']
            assert logits.dtype == np.float32 and np.isfinite(logits).all()
            assert logits.shape == (len(prefs), len(arrays['labels']))
            independent = [recompute(z, arrays['labels'], arrays['sensitive']) for z in logits]
            _equal(metrics['reports'], independent)
            _equal(metrics['mean_bce'], float(np.mean([r['bce'] for r in independent])))
            _equal(metrics['test_hv'], hypervolume([[r['bce'], r['equalized_odds_difference']] for r in independent]))
            for name, key in [('labels', 'labels'), ('sensitive', 'groups'), ('row_indices', 'row_indices')]:
                identity = marker['test_identity'][key]
                a = np.ascontiguousarray(arrays[name])
                assert list(a.shape) == identity['shape'] and str(a.dtype) == identity['dtype']
                assert hashlib.sha256(a.tobytes()).hexdigest() == identity['sha256']
        _equal(marker['test_identity'], protocol['data_preflight']['datasets'][job['dataset']]['splits']['test']['identity'])
        assert metrics['used_for_selection'] is False and metrics['split'] == 'test'
        if completed:
            _equal(result['test_metrics'], metrics)
            eligible.append(dict(dataset=job['dataset'], scheme=job['scheme'], seed=job['seed'],
                                 status='completed', test_metrics=metrics))
        row = {k:job[k] for k in ('job_id', 'dataset', 'scheme', 'seed', 'learning_rate', 'epochs', 'model_count')}
        row.update(training_status='completed', eligibility='eligible' if completed else 'pending_portability_audit',
                   eligible_for_final_comparison=completed, test_hv=metrics['test_hv'], mean_bce=metrics['mean_bce'],
                   completed_optimizer_updates=training['completed_optimizer_updates'],
                   completed_training_examples=training['completed_training_examples'])
        rows.append(row)
        for pref, values in zip(config['preference_first_coordinates'], metrics['reports']):
            preference_rows.append(dict(job_id=job['job_id'], dataset=job['dataset'], scheme=job['scheme'],
                seed=job['seed'], preference_first_coordinate=pref, eligibility=row['eligibility'], metrics=values))
    stats = summarize(eligible, config)
    for group in stats['groups']:
        group['pending_seeds'] = [r['seed'] for r in rows if r['dataset'] == group['dataset'] and
                                 r['scheme'] == group['scheme'] and not r['eligible_for_final_comparison']]
        assert group['missing_seeds'] == group['pending_seeds']
        group['unrecorded_reason'] = 'pending_portability_audit' if group['pending_seeds'] else None
    assert len(eligible) == 17 and all(p['quality_difference'] is None for p in stats['paired_contrasts'])
    for name, wanted in evidence.items():
        assert sha(run/name) == wanted, name
    output.mkdir(parents=True)
    with (output/'per-seed.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    payloads = {'per-preference.json': preference_rows, 'formal-summary.json': stats,
                'audit-receipt.json': dict(protocol_digest=digest, planned=20, trained=20, eligible=17, pending=3,
                    metric_recomputation='independent NumPy counts, softplus and rectangle HV for all 20 saved predictions',
                    audit_scope='Verify saved receipts and final checkpoint hashes; no new training, inference or full trajectory replay',
                    formal_results_modified=False, source_evidence_sha256=evidence,
                    builder_sha256=sha(Path(__file__))) }
    for name, value in payloads.items():
        (output/name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(dict(rows=len(rows), preferences=len(preference_rows), checked_files=len(evidence),
                         groups=stats['groups']), default=str))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    build(args.run.resolve(), args.output.resolve())
