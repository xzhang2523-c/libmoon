"""Independent CPU-only audit of scaled-LP attempt queues; never edits experiments."""
import argparse
import copy
import csv
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.summarize_many_objective import (read, sha, require, confined, key,
    development_jobs, index_rows, independent_selection, final_plan, aggregate, audit_record)
from scripts.scaled_lp_plan import calibration_jobs, plan_counts


def match_attempt(directory, row):
    terminal = [p for p in sorted(directory.glob('attempt-*/result.json'))
                if read(p)['status'] in ('completed', 'algorithm_error', 'timeout')]
    require(len(terminal) == 1, 'Missing or duplicate terminal attempts; no best-attempt selection')
    require(read(terminal[0]) == row, 'Aggregate/result mismatch')
    return terminal[0].parent


def audit(root, identity_supplement=None):
    root = Path(root).resolve()
    p = read(root/'protocol.json'); digest = sha(root/'protocol.json')
    manifest = read(root/'manifest.json')
    require(manifest.get('protocol.json') == digest, 'Protocol manifest mismatch')
    for name, expected in manifest.items():
        require(sha(confined(root, name)) == expected, 'Snapshot changed')
    require(p['execution']['lp_scaling'] is True, 'Wrong numerical policy')
    counts = plan_counts(p)
    warnings = []
    for m in p['methods']:
        actual = sha(root/'source'/m['implementation'])
        if actual != m['implementation_sha256']:
            warnings.append(dict(method=m['id'], issue='stale redundant implementation hash',
                declared=m['implementation_sha256'], actual=actual,
                authoritative_source='verified source snapshot manifest'))
    reconciled = []
    if identity_supplement is not None:
        correction = read(identity_supplement)
        require(correction['protocol_sha256'] == digest and
                correction['manifest_sha256'] == sha(root/'manifest.json'), 'Supplement identity mismatch')
        expected = {m['id']:sha(root/'source'/m['implementation']) for m in p['methods']}
        require(correction['actual_implementation_sha256'] == expected, 'Supplement source mismatch')
        reconciled, warnings = warnings, []
    refs = {}
    for name, ref in p['reference_fronts'].items():
        path = confined(root, ref['path'])
        require(sha(path) == ref['sha256'], 'Reference changed')
        refs[name] = np.load(path, allow_pickle=False)
    tasks = {t['id']:t for t in p['tasks']}
    # Capture atomic list snapshots once. Later worker progress is excluded.
    rows = {phase:read(root/f'{phase}-results.json') if (root/f'{phase}-results.json').exists() else []
            for phase in ('calibration','development','evaluation')}
    index_rows(rows['development'], set(development_jobs(p)), 'development', digest)
    selection = None
    if (root/'selection.json').exists():
        selection = independent_selection(rows['development'], p, digest)
        require(read(root/'selection.json') == selection['selections'], 'Selection mismatch')
    jobs, blocked = final_plan(p, selection) if selection else ([], [])
    index_rows(rows['evaluation'], set(jobs), 'evaluation', digest)
    if (root/'evaluation-binding.json').exists():
        require(selection is not None, 'Binding before selection')
        require(read(root/'evaluation-binding.json') == dict(selection_sha256=sha(root/'selection.json'),
            jobs=[list(j) for j in jobs], blocked=blocked), 'Evaluation binding mismatch')
    else:
        require(not rows['evaluation'], 'Evaluation lacks binding')
    plans = dict(calibration=calibration_jobs(p),
                 development=development_jobs(p), evaluation=jobs)
    evidence = {}; checked = 0
    for phase, records in rows.items():
        require([key(r) for r in records] == plans[phase][:len(records)], 'Queue order/identity mismatch')
        for i, row in enumerate(records):
            require(row['protocol_sha256'] == digest and row['lp_scaling'] is True
                    and row['phase'] == phase, 'Mixed policy or phase')
            t, m, lr, seed = key(row)
            folder = match_attempt(root/phase/f'{i:04d}-{t}-{m}-lr{lr}-s{seed}', row)
            evidence[str((folder/'result.json').relative_to(root))] = sha(folder/'result.json')
            q = copy.deepcopy(p)
            if phase == 'calibration':
                q['budget']['gradient_updates'] = 20
            if row['status'] == 'timeout':
                require(row.get('error') == 'Predetermined 10800-second worker deadline exceeded', 'Unknown timeout provenance')
                continue  # The runner writes no complete artifact inventory for deadline outcomes.
            checked += audit_record(folder, row, tasks[t], q, refs[tasks[t]['reference_key']])
            if row['status'] == 'completed':
                from pymoo.problems import get_problem
                oracle = get_problem(tasks[t]['problem'], n_var=tasks[t]['variables'], n_obj=tasks[t]['objectives'])
                with np.load(folder/'trajectory.npz', allow_pickle=False) as a:
                    x,y = a['evaluated_x'],a['evaluated_y']
                    require(np.isfinite(x).all() and ((x>=0)&(x<=1)).all(), 'Invalid trajectory')
                    np.testing.assert_allclose(y, oracle.evaluate(x), rtol=2e-8, atol=2e-9)
    if rows['development']:
        require(len(rows['calibration']) == counts['calibration'] and all(r['status']=='completed' for r in rows['calibration']), 'Calibration gate failed')
    summary = aggregate(rows['evaluation'], p, digest, selection)
    complete = False
    if (root/'final-slots.json').exists():
        require(read(root/'final-slots.json') == rows['evaluation']+blocked, 'Final slots mismatch')
        require(len(rows['evaluation'])+len(blocked) == counts['evaluation'], 'Incomplete final roster')
        complete = True
    return dict(protocol_sha256=digest, manifest_sha256=sha(root/'manifest.json'),
        audit_script_sha256=sha(__file__), metadata_warnings=warnings, reconciled_metadata=reconciled,
        identity_supplement_sha256=sha(identity_supplement) if identity_supplement else None,
        calibration_recorded=len(rows['calibration']), development_recorded=len(rows['development']),
        calibration_planned=counts['calibration'],
        development_planned=counts['development'], evaluation_recorded=len(rows['evaluation']), evaluation_planned=counts['evaluation'],
        selection_verified=selection is not None, execution_complete=complete,
        publication_ready=complete and not warnings and summary['full_comparison_ready'],
        result_hashes=evidence, artifact_hashes_verified=checked,
        scope='Independent selection, endpoints, metrics, trajectory objectives and costs. Timeout records: identity only. Not per-step LP re-solving.',
        **summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--identity-supplement',type=Path)
    a=parser.parse_args()
    require(not a.output.resolve().is_relative_to(a.run_root.resolve()), 'Output must be outside experiment')
    result=audit(a.run_root, a.identity_supplement)
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    with (a.output/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['task','method','completed','planned','failed','blocked','missing','hv_mean','hv_std','igd_plus_mean','igd_plus_std'])
        for g in result['groups']:
            stats=g['statistics']
            w.writerow([g[k] for k in ('task','method','completed','planned','failed','blocked','missing')]+[
                stats[m][s] if stats else '' for m in ('hv','igd_plus') for s in ('mean','sample_std')])
    print(json.dumps({k:result[k] for k in ('calibration_recorded','development_recorded','evaluation_recorded','publication_ready','metadata_warnings')},indent=2))


if __name__=='__main__':
    main()
