"""Freeze and run the full real-data development grid; never load the test split."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import time
import zipfile

import torch

from libmoon.util.mtl import get_dataset
from scripts.audit_tabular_trial import audit_trial
from scripts.benchmark_vlmop1 import write_json
from scripts.calibrate_tabular_costs import cuda_processes
from scripts.prepare_formal_evaluation import digest
from scripts.run_formal_evaluation import execution_lock, now, runtime, verify_hashes
from scripts.tabular_checkpoint import dataset_identity
from scripts.tabular_trial import run_trial
from scripts.tabular_validation import select_configuration

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'benchmarks/formal-tabular-development'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grid(config):
    axes = ([d['id'] for d in config['datasets']], config['schemes'],
            config['learning_rates'], config['development_seeds'])
    if any(not a or len(a) != len(set(a)) for a in axes):
        raise ValueError('Unique nonempty grid axes required')
    if set(config['development_seeds']) & set(config['evaluation_seeds']):
        raise ValueError('Development/evaluation seed overlap')
    jobs = []
    for dataset, scheme, lr, seed in itertools.product(*axes):
        job = dict(dataset=dataset, scheme=scheme, learning_rate=lr, seed=seed, phase='development')
        jobs.append(dict(job, job_id=digest(job)[:24]))
    return jobs


def configure_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no CPU fallback')
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise RuntimeError('Declared deterministic CUBLAS setting required')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def check_gpu(output):
    observations = []
    competitors = [pid for pid in cuda_processes(observations) if pid != os.getpid()]
    with (output / 'gpu-observations.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(observations[0]) + '\n')
    if competitors:
        raise RuntimeError(f'Other GPU compute processes present: {len(competitors)}')


def freeze(output):
    configure_cuda()
    design = read(ROOT / 'docs/evaluation_protocol.json')['tabular']
    calibration = ROOT / 'reports/tabular-real-cost-calibration'
    verify_hashes(calibration, read(calibration / 'manifest-sha256.json'))
    measured = read(calibration / 'summary.json')
    if measured['status'] != 'calibration_completed' or len(measured['results']) != 4:
        raise ValueError('Four completed real calibration cells required')
    if not all(r['audit']['objective_and_optimizer_trajectory_verified'] for r in measured['results']):
        raise ValueError('Full calibration trajectory audit required')
    budget = read(ROOT / 'reports/tabular-development-budget.json')
    if budget['calibration_manifest_sha256'] != sha(calibration / 'manifest-sha256.json'):
        raise ValueError('Budget calibration identity mismatch')
    if sha(ROOT / 'docs/evaluation_protocol.json') != read(calibration / 'protocol.json')['source_sha256']['docs/evaluation_protocol.json']:
        raise ValueError('Design differs from calibration')
    sources = list((ROOT / 'libmoon').rglob('*.py')) + list((ROOT / 'libmoon/config').rglob('*.json'))
    sources += list((ROOT / 'scripts').glob('*.py'))
    evidence = ['docs/evaluation_protocol.json', 'docs/EXTERNAL_INTERRUPTION_POLICY.md',
                'docs/validation/tabular-data-preflight/data-preflight.json',
                'reports/tabular-real-cost-calibration/manifest-sha256.json',
                'reports/tabular-development-budget.json']
    sources += [ROOT / name for name in evidence]
    jobs = grid(design)
    if len(jobs) != 24 or budget['development_trials'] != 24:
        raise ValueError('Declared 24-trial full grid required')
    protocol = dict(id='tabular-development-v1', status='frozen', phase='development',
                    created_at=now(), config=design, jobs=jobs, runtime=runtime(),
                    source_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(set(sources))},
                    data_preflight=read(ROOT / evidence[2]),
                    estimated_storage_bytes=budget['estimated_storage_bytes'],
                    deterministic=True, tf32=False, checkpoint_policy='all epochs retained',
                    audit_policy='full same-device trajectory replay of each terminal trial',
                    retry_policy='No terminal trial retried; externally interrupted trials archived and retried unchanged with explicit cause ledger.',
                    selection_policy='Full grid then mean validation HV; tie mean BCE, earlier epoch, lower learning rate. All seeds required per eligible candidate.',
                    timing_role='Includes validation, I/O and full replay; not a speed ranking',
                    test_access=False)
    output.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(output / 'source.zip', 'x', zipfile.ZIP_DEFLATED) as archive:
        for name in protocol['source_sha256']:
            archive.write(ROOT / name, name)
    write_json(output / 'protocol.json', protocol)
    write_json(output / 'freeze.json', dict(protocol_sha256=sha(output / 'protocol.json'), source_zip_sha256=sha(output / 'source.zip')))
    print(f'Frozen {len(jobs)} trials; no training executed.', flush=True)


def validate(output):
    frozen = read(output / 'freeze.json')
    if sha(output / 'protocol.json') != frozen['protocol_sha256'] or sha(output / 'source.zip') != frozen['source_zip_sha256']:
        raise ValueError('Frozen protocol/archive changed')
    protocol = read(output / 'protocol.json')
    verify_hashes(ROOT, protocol['source_sha256'])
    if grid(protocol['config']) != protocol['jobs'] or runtime() != protocol['runtime']:
        raise ValueError('Runtime or job grid changed')
    return protocol


def checked_inventory(folder):
    result = read(folder / 'result.json')
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file() and p != folder / 'result.json'}
    if actual != set(result['artifacts']):
        raise ValueError('Terminal artifact inventory changed')
    verify_hashes(folder, result['artifacts'])
    return result


def recover_external(output, job_id, reason):
    """Caller must hold OS lock; require an identified external cause, never performance."""
    protocol = validate(output)
    if job_id not in {j['job_id'] for j in protocol['jobs']} or not reason.strip():
        raise ValueError('Known job and nonempty external-cause evidence required')
    source = (output / 'runs' / job_id).resolve()
    if not source.is_relative_to(output.resolve()) or not source.is_dir():
        raise ValueError('Interrupted run directory required')
    if (source / 'result.json').exists():
        raise ValueError('Terminal trials cannot be retried; audit existing result')
    archive_root = output / 'interruptions' / job_id
    archive_root.mkdir(parents=True, exist_ok=True)
    attempt = len(list(archive_root.glob('attempt-*'))) + 1
    target = (archive_root / f'attempt-{attempt:03d}').resolve()
    if not target.is_relative_to(output.resolve()) or target.exists():
        raise ValueError('Unsafe or existing archive target')
    inventory = {p.relative_to(source).as_posix(): sha(p) for p in source.rglob('*') if p.is_file()}
    # The ledger is inside the archived directory so move and retry authorization cannot diverge.
    write_json(source / 'external-interruption.json', dict(job_id=job_id, reason=reason, archived_at=now(),
               global_attempt=attempt, next_attempt=attempt+1, available_files=inventory,
               missing_interrupted_work='unknown', policy='docs/EXTERNAL_INTERRUPTION_POLICY.md'))
    source.rename(target)
    print(f'Archived interrupted attempt {attempt}: {target}', flush=True)


def load_data(protocol, name):
    kwargs = dict(data_root=ROOT / 'libmoon/problem/mtl/mtl_data')
    if name == 'credit':
        kwargs['credit_features'] = 'baseline'
    preflight = protocol['data_preflight']['datasets'][name]
    if sha(kwargs['data_root'] / name / f'{name}.csv') != preflight['raw_csv_sha256']:
        raise ValueError('Raw dataset changed')
    datasets = [get_dataset(name, type=split, **kwargs) for split in ('train', 'val')]
    for split, data in zip(('train', 'val'), datasets):
        if dataset_identity(data) != preflight['splits'][split]['identity']:
            raise ValueError('Encoded dataset changed')
    return datasets


def run(output):
    configure_cuda()
    protocol = validate(output)
    config = protocol['config']; protocol_digest = digest(protocol)
    runs = output / 'runs'; runs.mkdir(exist_ok=True)
    expected = {j['job_id'] for j in protocol['jobs']}
    if {p.name for p in runs.iterdir()} - expected:
        raise ValueError('Unexpected trial directory')
    required = protocol['estimated_storage_bytes']
    stored = sum(p.stat().st_size for p in runs.rglob('*') if p.is_file())
    if shutil.disk_usage(output).free < max(required-stored, 0) * 1.25 + 5_000_000_000:
        raise RuntimeError('Insufficient disk headroom for full retained development evidence')
    data = {}; terminal = []
    def state(status, **extra):
        write_json(output / 'ACTIVE_RUN.json', dict(status=status, pid=os.getpid(), updated_at=now(),
                   protocol_digest=protocol_digest, completed_and_audited=len(terminal), planned=len(expected), **extra))
    state('running')
    for index, job in enumerate(protocol['jobs']):
        validate(output); check_gpu(output)
        identity = {k: v for k, v in job.items() if k != 'job_id'}
        identity['protocol_digest'] = protocol_digest
        folder = runs / job['job_id']
        if job['dataset'] not in data:
            data[job['dataset']] = load_data(protocol, job['dataset'])
        train, val = data[job['dataset']]
        state('running', job=job, stage='training_or_existing_result')
        if folder.exists() and not (folder / 'result.json').exists():
            raise RuntimeError(f'Interrupted trial {job["job_id"]}; investigate cause and archive explicitly before retry')
        if not folder.exists():
            print(f'{index+1}/24 start {job}', flush=True)
            run_trial(train, val, dataset_name=job['dataset'], scheme=job['scheme'], seed=job['seed'],
                      learning_rate=job['learning_rate'], config=config, folder=folder,
                      phase='development', protocol_digest=protocol_digest)
        result = checked_inventory(folder)
        if any(result.get(k) != v for k, v in identity.items()):
            raise ValueError('Terminal identity mismatch')
        validate(output); check_gpu(output)
        state('running', job=job, stage='full_trajectory_audit')
        receipt_path = output / 'audits' / f'{job["job_id"]}.json'
        binding = dict(protocol_digest=protocol_digest, result_sha256=sha(folder / 'result.json'))
        receipt = read(receipt_path) if receipt_path.exists() else None
        if receipt is None or any(receipt.get(k) != v for k, v in binding.items()):
            tick = time.perf_counter()
            audited = audit_trial(folder, train=train, validation=val, expected_identity=identity,
                                  expected_config=config, device='cuda', replay_completed_training=True)
            receipt = dict(binding, audit=audited, audit_seconds=time.perf_counter()-tick, finished_at=now())
            write_json(receipt_path, receipt)
        if result['status'] == 'completed' and not receipt['audit']['objective_and_optimizer_trajectory_verified']:
            raise ValueError('Complete trial lacks full trajectory audit')
        terminal.append(result)
        state('running', job=job, stage='audited')
        print(f'{index+1}/24 audited {job["job_id"]}: {result["status"]}', flush=True)
        gc.collect(); torch.cuda.empty_cache()
    validate(output)
    selections = []
    for dataset, scheme in itertools.product([d['id'] for d in config['datasets']], config['schemes']):
        records = [record for r in terminal if r['dataset'] == dataset and r['scheme'] == scheme for record in r['validation_records']]
        selections.append(select_configuration(records, dataset=dataset, scheme=scheme,
                          seeds=config['development_seeds'], learning_rates=config['learning_rates'],
                          max_epochs=config['max_development_epochs']))
    write_json(output / 'selection.json', dict(protocol_digest=protocol_digest, selections=selections,
               result_sha256={j['job_id']: sha(runs / j['job_id'] / 'result.json') for j in protocol['jobs']}, test_access=False))
    state('completed', successful=sum(r['status']=='completed' for r in terminal),
          failed=sum(r['status']!='completed' for r in terminal))
    print('Full development grid audited and validation selections saved; no test evaluation.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--freeze', action='store_true')
    action.add_argument('--run', action='store_true')
    action.add_argument('--recover-external', metavar='JOB_ID')
    parser.add_argument('--reason', default='')
    args = parser.parse_args()
    if args.freeze:
        freeze(args.output)
    else:
        with execution_lock(args.output), execution_lock(ROOT / 'benchmarks/formal-synthetic-evaluation'):
            if args.recover_external:
                recover_external(args.output, args.recover_external, args.reason)
            else:
                try:
                    run(args.output)
                except BaseException as exc:
                    write_json(args.output / 'STOPPED.json', dict(time=now(), pid=os.getpid(), error_type=type(exc).__name__, error=str(exc)))
                    active = read(args.output / 'ACTIVE_RUN.json') if (args.output / 'ACTIVE_RUN.json').exists() else {}
                    write_json(args.output / 'ACTIVE_RUN.json', dict(active, status='stopped', updated_at=now(), error=str(exc)))
                    raise
