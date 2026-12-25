"""Prepare the final job manifest only after a fresh, complete development audit.

No optimizer is executed by this command. Freeze and execution of the final
software snapshot are separate from selecting the development learning rates.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.formal_metrics import select_development
from scripts.formal_problems import validate_task


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def build_plan(protocol, records, audited_selection):
    """Re-select from the full declared grid; never accept a hand-edited rate."""
    if protocol.get('phase') != 'development' or protocol.get('status') != 'frozen':
        raise ValueError('A frozen development protocol is required')
    config = protocol['synthetic']
    selection = select_development(records, config, digest(protocol))
    if selection != audited_selection:
        raise ValueError('Audited selection does not match the complete development records')
    development = set(config['development_seeds'])
    historical = set(protocol['all_previously_used_seeds'])
    seeds = config['evaluation_seeds']
    if len(set(seeds)) != len(seeds) or set(seeds) & (development | historical):
        raise ValueError('Evaluation seeds must be unique and disjoint from prior seeds')
    tasks = config['evaluation_tasks']
    if len({t['id'] for t in tasks}) != len(tasks):
        raise ValueError('Duplicate evaluation task identifiers')
    for task in tasks:
        validate_task(task)
    if config['nsga2']['population'] != config['particles'] or config['nsga2']['offspring'] != config['particles']:
        raise ValueError('NSGA-II population and offspring must match the declared point budget')
    methods = [m['id'] for m in config['methods']]
    if len(set(methods)) != len(methods) or 'nsga2' in methods:
        raise ValueError('Duplicate or reserved native method identifiers')
    if config['particles'] <= 0 or config['updates'] <= 0:
        raise ValueError('Positive population and update budget required')
    jobs = []
    for task, method, seed in itertools.product(tasks, methods + ['nsga2'], seeds):
        external = method == 'nsga2'
        selected = None if external else selection['methods'][method]
        blocked = not external and selected['status'] != 'selected'
        identity = dict(phase='evaluation', task=task['id'], method=method, seed=seed,
                        development_protocol_digest=digest(protocol))
        jobs.append(dict(identity, job_id=digest(identity)[:24],
                         status='development_failed' if blocked else 'planned_not_executed',
                         learning_rate=None if external or blocked else selected['learning_rate'],
                         device=config['nsga2']['device'] if external else config['device'],
                         dtype=config['nsga2']['dtype'] if external else config['dtype'],
                         objective_point_budget=config['particles'] * (config['updates'] + 1)))
    return dict(schema_version=1, status='prepared_not_frozen_not_executed',
                development_protocol_digest=digest(protocol),
                selection=selection, synthetic=config, expected_jobs=len(jobs),
                executable_jobs=sum(j['status']=='planned_not_executed' for j in jobs),
                development_failed_jobs=sum(j['status']=='development_failed' for j in jobs),
                jobs=jobs, evaluation_seeds_executed=False,
                remaining_gates=['freeze final code and runtime', 'validate final execution and independent audit runner'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'reports/formal-evaluation-preparation.json')
    args = parser.parse_args()
    # This is deliberately a fresh numerical audit, not a Boolean flag from an
    # old audit-progress.json. A partial grid exits before creating a job plan.
    subprocess.run([sys.executable, str(ROOT/'scripts/audit_formal_development.py')], cwd=ROOT, check=True)
    development = ROOT/'benchmarks/formal-synthetic-development'
    protocol = json.loads((development/'protocol.json').read_text())
    record_paths = sorted((development/'runs').glob('*/result.json'))
    records = [json.loads(path.read_text()) for path in record_paths]
    selection = json.loads((development/'audited-selection.json').read_text())
    plan = build_plan(protocol, records, selection)
    # Bind the exact numerical inputs that just passed the full audit, as well
    # as its implementation. This is a preparation identity, not a final run ID.
    evidence = [development/'protocol.json', development/'source.zip',
                development/'audited-selection.json', development/'audit-progress.json']
    for path, record in zip(record_paths, records):
        evidence.append(path)
        evidence.extend(path.parent/name for name in record['artifacts'])
    evidence += [ROOT/'scripts/audit_formal_development.py', Path(__file__),
                 ROOT/'scripts/audit_cost_events.py',
                 ROOT/'scripts/formal_metrics.py', ROOT/'scripts/formal_problems.py',
                 ROOT/'scripts/synthetic_suite.py']
    plan['evidence_sha256'] = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in evidence}
    plan['preparation_digest'] = digest(plan)
    text = json.dumps(plan, indent=2) + '\n'
    if args.output.exists() and args.output.read_text() != text:
        raise ValueError('Existing preparation differs; retain it and use a new output path')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding='utf-8')
    print(json.dumps(dict(output=str(args.output), expected_jobs=plan['expected_jobs'],
                         executable_jobs=plan['executable_jobs'], status=plan['status']), indent=2))


if __name__ == '__main__':
    main()
