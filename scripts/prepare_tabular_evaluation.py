"""Verify the complete development evidence and prepare fixed final jobs without executing them."""
import argparse
import itertools
from pathlib import Path

from scripts.benchmark_vlmop1 import write_json
from scripts.prepare_formal_evaluation import digest
from scripts.run_formal_evaluation import execution_lock, verify_hashes
from scripts.run_tabular_development import ROOT, checked_inventory, grid, read, sha
from scripts.tabular_validation import select_configuration
from scripts.tabular_cost_accounting import summarize_costs


def execution_evidence(development, protocol):
    """Carry supplemental execution identity into the final plan and its digest."""
    development = Path(development)
    policy_path = development / 'EXECUTION_POLICY.json'
    archives = sorted((development / 'execution-amendments').glob('*/amendment.json'))
    observations = development / 'gpu-observations.jsonl'
    shared_observed = observations.exists() and 'shared_gpu_quality_only' in observations.read_text(encoding='utf-8')
    if not policy_path.exists():
        if archives or shared_observed:
            raise ValueError('Execution amendment policy missing')
        return dict(policy='original_frozen_runner', isolated_speed_evidence=False), {}
    policy = read(policy_path)
    if policy['policy'] != 'shared_gpu_quality_only' or policy['isolated_speed_evidence'] is not False:
        raise ValueError('Unknown execution policy or invalid speed claim')
    current = (development / policy['amendment']).resolve()
    allowed = {p.parent.resolve() for p in archives}
    if current not in allowed:
        raise ValueError('Execution policy does not identify an archived amendment')
    evidence = {'EXECUTION_POLICY.json': sha(policy_path)}
    for path in archives:
        entry = read(path)
        source = path.parent / 'run_tabular_development_shared_gpu.py'
        if entry['base_protocol_digest'] != digest(protocol) or sha(source) != entry['extension_sha256']:
            raise ValueError('Execution amendment identity mismatch')
        if path.parent.resolve() == current and entry['extension_sha256'] != policy['extension_sha256']:
            raise ValueError('Current execution extension differs')
        for job, expected in entry['existing_terminal_sha256'].items():
            if job not in {j['job_id'] for j in protocol['jobs']} or sha(development/'runs'/job/'result.json') != expected:
                raise ValueError('Previously completed result changed after execution amendment')
        for item in (path, source):
            evidence[item.relative_to(development).as_posix()] = sha(item)
    if not observations.exists():
        raise ValueError('Shared GPU observations missing')
    evidence['gpu-observations.jsonl'] = sha(observations)
    return dict(policy=policy['policy'], amendments=len(archives), isolated_speed_evidence=False,
                scope='GPU sharing permitted by explicit execution amendments; timing is not isolated speed evidence.'), evidence


def selections_from_results(protocol, results):
    config = protocol['config']
    expected = grid(config)
    if protocol['jobs'] != expected or len(results) != len(expected):
        raise ValueError('Full declared development grid required')
    indexed = {}
    for result in results:
        identity = {k: result[k] for k in ['dataset', 'scheme', 'learning_rate', 'seed', 'phase']}
        key = digest(identity)[:24]
        if key in indexed or result['protocol_digest'] != digest(protocol):
            raise ValueError('Duplicate trial or incorrect protocol identity')
        indexed[key] = result
    if set(indexed) != {j['job_id'] for j in expected}:
        raise ValueError('Unexpected or missing development trial')
    selections = []
    for dataset, scheme in itertools.product([d['id'] for d in config['datasets']], config['schemes']):
        records = [row for result in results if (result['dataset'], result['scheme']) == (dataset, scheme)
                   for row in result['validation_records']]
        selections.append(select_configuration(records, dataset=dataset, scheme=scheme,
                          seeds=config['development_seeds'], learning_rates=config['learning_rates'],
                          max_epochs=config['max_development_epochs']))
    return selections


def build_plan(protocol, selections):
    config = protocol['config']; seeds = config['evaluation_seeds']
    if not seeds or len(seeds) != len(set(seeds)) or set(seeds) & (set(config['development_seeds']) | {0, 1, 2, 73}):
        raise ValueError('Final seeds must be unique and separate from development/calibration')
    wanted = set(itertools.product([d['id'] for d in config['datasets']], config['schemes']))
    indexed = {(s['dataset'], s['scheme']): s for s in selections}
    if set(indexed) != wanted or len(indexed) != len(selections):
        raise ValueError('One selection per dataset/scheme required')
    jobs = []
    for dataset, scheme in itertools.product([d['id'] for d in config['datasets']], config['schemes']):
        selected = indexed[dataset, scheme]
        if selected['status'] not in {'selected', 'development_failed'}:
            raise ValueError('Unknown selection state')
        ready = selected['status'] == 'selected'
        if ready and (selected['learning_rate'] not in config['learning_rates'] or
                      type(selected['epoch']) is not int or not 1 <= selected['epoch'] <= config['max_development_epochs']):
            raise ValueError('Unplanned selected learning rate/epoch')
        for seed in seeds:
            job = dict(phase='evaluation', dataset=dataset, scheme=scheme, seed=seed,
                       learning_rate=selected['learning_rate'] if ready else None,
                       epochs=selected['epoch'] if ready else None,
                       development_protocol_digest=digest(protocol))
            jobs.append(dict(job, job_id=digest(job)[:24], status='planned_not_executed' if ready else 'development_failed',
                             model_count=1 if scheme == 'preference_conditioned' else len(config['preference_first_coordinates'])))
    return dict(status='prepared_not_frozen_not_executed', development_protocol_digest=digest(protocol),
                config=config, selections=selections, jobs=jobs, planned_trials=len(jobs),
                individual_model_trainings=sum(j['model_count'] for j in jobs),
                executable_trials=sum(j['status']=='planned_not_executed' for j in jobs),
                test_predictions_executed=False,
                remaining=['implement and validate final-seed training and test inference',
                           'freeze final execution code and environment', 'execute final grid and independent metric replay'],
                evidence_scope='Development receipts and all raw artifact hashes verified; selection recomputed from complete validation records. Preparation does not rerun gradients.')


def prepare(development, output):
    development = Path(development); output = Path(output)
    if output.exists():
        raise FileExistsError('Preparation output already exists')
    with execution_lock(development):
        frozen = read(development/'freeze.json')
        if sha(development/'protocol.json') != frozen['protocol_sha256'] or sha(development/'source.zip') != frozen['source_zip_sha256']:
            raise ValueError('Frozen development identity changed')
        protocol = read(development/'protocol.json')
        verify_hashes(ROOT, protocol['source_sha256'])
        active = read(development/'ACTIVE_RUN.json')
        if active['status'] != 'completed' or active['protocol_digest'] != digest(protocol):
            raise ValueError('Development grid not completed')
        jobs = protocol['jobs']; runs = development/'runs'
        if {p.name for p in runs.iterdir()} != {j['job_id'] for j in jobs}:
            raise ValueError('Development trial directory coverage mismatch')
        results = []; evidence = {}
        for job in jobs:
            folder = runs/job['job_id']; result = checked_inventory(folder)
            receipt_path = development/'audits'/f'{job["job_id"]}.json'
            receipt = read(receipt_path); audited = receipt['audit']
            if receipt['protocol_digest'] != digest(protocol) or receipt['result_sha256'] != sha(folder/'result.json'):
                raise ValueError('Audit receipt identity mismatch')
            if result['status'] not in {'completed', 'nonfinite', 'algorithm_error'}:
                raise ValueError('Unknown terminal trial status')
            complete = result['status'] == 'completed'; epochs = result['completed_epochs']
            if complete and (epochs != protocol['config']['max_development_epochs'] or not audited['objective_and_optimizer_trajectory_verified']):
                raise ValueError('Complete trial lacks full-budget trajectory audit')
            if audited['trial_status'] != result['status'] or audited['completed_epochs'] != epochs:
                raise ValueError('Audit terminal state differs')
            if [r['epoch'] for r in audited['completed_epoch_trajectory_audits']] != list(range(1, epochs+1)):
                raise ValueError('Trajectory audit epoch coverage mismatch')
            for path in [folder/'result.json', receipt_path]:
                evidence[path.relative_to(development).as_posix()] = sha(path)
            results.append(result)
        selected = selections_from_results(protocol, results)
        stored = read(development/'selection.json')
        expected_hashes = {j['job_id']: sha(runs/j['job_id']/'result.json') for j in jobs}
        if stored['selections'] != selected or stored['result_sha256'] != expected_hashes or stored['protocol_digest'] != digest(protocol):
            raise ValueError('Saved selection differs from recomputed full grid')
        for name in ['protocol.json', 'source.zip', 'freeze.json', 'selection.json']:
            evidence[name] = sha(development/name)
        plan = build_plan(protocol, selected)
        execution, supplemental = execution_evidence(development, protocol)
        evidence.update(supplemental)
        plan['development_execution'] = execution
        plan['development_training_costs'] = summarize_costs(results)
        plan.update(development_evidence_sha256=evidence, preparation_source_sha256=sha(Path(__file__)))
        plan['preparation_digest'] = digest(plan)
        write_json(output, plan)
        return plan


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', type=Path, default=ROOT/'benchmarks/formal-tabular-development')
    parser.add_argument('--output', type=Path, default=ROOT/'reports/tabular-evaluation-preparation.json')
    args = parser.parse_args()
    plan = prepare(args.development, args.output)
    print(f'Prepared {plan["planned_trials"]} final trials; {plan["executable_trials"]} executable. No final training or test access.')
