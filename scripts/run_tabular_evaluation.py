"""Freeze and execute final tabular evaluation after complete development and CUDA checks."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
from pathlib import Path
import shutil
import uuid
import zipfile

import torch

from libmoon.util.mtl import get_dataset
from scripts.benchmark_vlmop1 import write_json
from scripts.prepare_formal_evaluation import digest
from scripts.prepare_tabular_evaluation import prepare
from scripts.run_formal_evaluation import execution_lock, now, runtime, verify_hashes
from scripts.run_tabular_development import ROOT, check_gpu, configure_cuda, load_data, read, sha
from scripts.tabular_checkpoint import dataset_identity
from scripts.tabular_final_pipeline import execute_selected_trial
from scripts.run_tabular_development_shared_gpu import observe_shared_gpu

DEFAULT = ROOT/'benchmarks/formal-tabular-evaluation'
DEVELOPMENT = ROOT/'benchmarks/formal-tabular-development'
CUDA_CHECK = ROOT/'reports/tabular-final-cuda-correctness'


def verify_cuda_evidence(folder):
    folder=Path(folder)
    manifest=read(folder/'manifest-sha256.json')
    actual={p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file() and p.name!='manifest-sha256.json'}
    if actual!=set(manifest):raise ValueError('CUDA validation inventory mismatch')
    verify_hashes(folder,manifest)
    summary=read(folder/'summary.json')
    expected={(dimension,scheme) for dimension in (87,88) for scheme in ['preference_conditioned','independent_fixed_preference_bank']}
    if summary['status']!='passed' or summary['device']!='cuda' or len(summary['cases'])!=4 or {(c['dimension'],c['scheme']) for c in summary['cases']}!=expected:
        raise ValueError('Four actual CUDA final-pipeline cases required')
    if summary['torch_version']!=torch.__version__ or summary['gpu']!=torch.cuda.get_device_name():
        raise ValueError('CUDA validation runtime differs')
    if any(not c['full_trajectory_verified'] or c['device']!='cuda' for c in summary['cases']):
        raise ValueError('CUDA trajectory coverage incomplete')
    sources=read(folder/'source-sha256.json')
    required={'scripts/tabular_final_pipeline.py','scripts/tabular_final_training.py','scripts/tabular_test_evaluation.py','scripts/check_tabular_final_devices.py'}
    if not required.issubset(sources):raise ValueError('CUDA validation source coverage incomplete')
    verify_hashes(ROOT,sources)
    return sha(folder/'manifest-sha256.json')


def freeze(output,preparation,development=DEVELOPMENT,cuda_check=CUDA_CHECK,*,allow_shared_gpu=False):
    configure_cuda()
    cuda_manifest=verify_cuda_evidence(cuda_check)
    plan=read(preparation)
    temporary=Path(preparation).parent/f'.verify-tabular-plan-{uuid.uuid4().hex}.json'
    try:
        checked=prepare(development,temporary)
        if checked!=plan:raise ValueError('Prepared final jobs differ from fresh complete development verification')
    finally:
        if temporary.is_file():temporary.unlink()
    if plan['planned_trials']!=20 or plan['individual_model_trainings']!=120:
        raise ValueError('Full final trial roster required')
    calibration=ROOT/'reports/tabular-real-cost-calibration'
    verify_hashes(calibration,read(calibration/'manifest-sha256.json'))
    costs={(r['dataset'],r['scheme']):r for r in read(calibration/'summary.json')['results']}
    estimated_bytes=0
    for job in plan['jobs']:
        if job['status']=='planned_not_executed':
            disk=costs[job['dataset'],job['scheme']]['storage']
            estimated_bytes+=disk['initial_checkpoint_bytes']+job['epochs']*max(disk['epoch_bytes'].values())
    preflight=read(Path(development)/'protocol.json')['data_preflight']
    files=list((ROOT/'libmoon').rglob('*.py'))+list((ROOT/'libmoon/config').rglob('*.json'))+list((ROOT/'scripts').glob('*.py'))
    protocol=dict(id='tabular-evaluation-v1',status='frozen',phase='evaluation',created_at=now(),plan=plan,
                  gpu_execution_policy='shared_gpu_quality_only' if allow_shared_gpu else 'exclusive_process_check',
                  data_preflight=preflight,runtime=runtime(),cuda_validation_manifest_sha256=cuda_manifest,
                  source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                  storage_estimate_bytes=estimated_bytes,storage_estimate_role='Calibration per-epoch evidence; headroom required; not guaranteed upper bound',
                  checkpoint_rule='fixed selected final epoch; no final validation selection',
                  test_rule='load test only after final training fully replayed; preserve original GPU metrics and report CPU class changes',
                  retry_rule='never retry terminal training by quality; preserve external interruption evidence before explicit recovery')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(output/'source.zip','x',zipfile.ZIP_DEFLATED) as archive:
        for name in protocol['source_sha256']:archive.write(ROOT/name,name)
    write_json(output/'protocol.json',protocol)
    write_json(output/'freeze.json',dict(protocol_sha256=sha(output/'protocol.json'),source_zip_sha256=sha(output/'source.zip')))
    print('Frozen 20 final trials; no final training or test inference executed.',flush=True)


def validate(output):
    output=Path(output);frozen=read(output/'freeze.json')
    if sha(output/'protocol.json')!=frozen['protocol_sha256'] or sha(output/'source.zip')!=frozen['source_zip_sha256']:
        raise ValueError('Final frozen identity changed')
    protocol=read(output/'protocol.json')
    verify_hashes(ROOT,protocol['source_sha256'])
    if runtime()!=protocol['runtime']:raise ValueError('Final runtime changed')
    if digest({k:v for k,v in protocol['plan'].items() if k!='preparation_digest'})!=protocol['plan']['preparation_digest']:
        raise ValueError('Final preparation identity changed')
    return protocol


def check_execution_gpu(output, protocol):
    policy = protocol.get('gpu_execution_policy', 'exclusive_process_check')
    if policy == 'shared_gpu_quality_only':
        observe_shared_gpu(output)
    elif policy == 'exclusive_process_check':
        check_gpu(output)
    else:
        raise ValueError('Unknown frozen GPU execution policy')


def test_loader(protocol,name):
    kwargs=dict(data_root=ROOT/'libmoon/problem/mtl/mtl_data')
    if name=='credit':kwargs['credit_features']='baseline'
    expected=protocol['data_preflight']['datasets'][name]
    if sha(kwargs['data_root']/name/f'{name}.csv')!=expected['raw_csv_sha256']:
        raise ValueError('Test raw dataset identity changed')
    test=get_dataset(name,type='test',**kwargs)
    if dataset_identity(test)!=expected['splits']['test']['identity']:
        raise ValueError('Test encoding changed')
    return test


def run(output):
    configure_cuda();output=Path(output);protocol=validate(output);plan=protocol['plan']
    runs=output/'runs';runs.mkdir(exist_ok=True)
    expected={j['job_id'] for j in plan['jobs']}
    if {p.name for p in runs.iterdir()}-expected:raise ValueError('Unknown final trial directory')
    stored=sum(p.stat().st_size for p in runs.rglob('*') if p.is_file())
    if shutil.disk_usage(output).free<1.25*max(protocol['storage_estimate_bytes']-stored,0)+5_000_000_000:
        raise RuntimeError('Insufficient final evidence storage headroom')
    completed=[];data={};protocol_digest=digest(protocol)
    def state(status,**extra):
        write_json(output/'ACTIVE_RUN.json',dict(status=status,pid=os.getpid(),updated_at=now(),protocol_digest=protocol_digest,
                   planned=len(plan['jobs']),recorded=len(completed),**extra))
    state('running')
    for index,job in enumerate(plan['jobs']):
        validate(output);check_execution_gpu(output,protocol);state('running',job=job)
        folder=runs/job['job_id']
        if job['status']=='development_failed':
            blocked=dict(job_id=job['job_id'],protocol_digest=protocol_digest,status='development_failed',
                         test_metrics=None,test_predictions_executed=False)
            if folder.exists():
                if {p.name for p in folder.iterdir()}!={'result.json'} or read(folder/'result.json')!=blocked:
                    raise ValueError('Blocked trial evidence differs')
            else:write_json(folder/'result.json',blocked)
            result=blocked
        else:
            if job['dataset'] not in data:data[job['dataset']]=load_data(protocol,job['dataset'])
            train,val=data[job['dataset']]
            print(f'{index+1}/{len(plan["jobs"])} final {job["dataset"]} {job["scheme"]} seed={job["seed"]} epochs={job["epochs"]}',flush=True)
            result=execute_selected_trial(plan,job['job_id'],folder,train=train,validation=val,
                     load_test=lambda name=job['dataset']:test_loader(protocol,name),
                     expected_test_identity=protocol['data_preflight']['datasets'][job['dataset']]['splits']['test']['identity'],
                     protocol_digest=protocol_digest,device=plan['config']['device'])
        completed.append(result);gc.collect();torch.cuda.empty_cache()
        state('running',job=job)
    validate(output)
    write_json(output/'completion.json',dict(protocol_digest=protocol_digest,recorded=len(completed),planned=len(plan['jobs']),
               statuses={status:sum(r['status']==status for r in completed) for status in sorted({r['status'] for r in completed})},
               result_sha256={job['job_id']:sha(runs/job['job_id']/'result.json') for job in plan['jobs']},
               interpretation='Fixed final runs and local audits complete; statistical comparison still requires full-grid reporting.'))
    state('completed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT)
    parser.add_argument('--preparation',type=Path,default=ROOT/'reports/tabular-evaluation-preparation.json')
    parser.add_argument('--allow-shared-gpu',action='store_true',help='Freeze quality-only shared GPU execution; applies only with --freeze')
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--freeze',action='store_true');action.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.allow_shared_gpu and not args.freeze:
        parser.error('--allow-shared-gpu is a freeze-time choice; --run follows the frozen policy')
    with execution_lock(ROOT/'benchmarks/formal-synthetic-evaluation'):
        if args.freeze:freeze(args.output,args.preparation,allow_shared_gpu=args.allow_shared_gpu)
        else:
            with execution_lock(args.output):
                try:run(args.output)
                except BaseException as exc:
                    current=read(args.output/'ACTIVE_RUN.json') if (args.output/'ACTIVE_RUN.json').exists() else {}
                    write_json(args.output/'ACTIVE_RUN.json',dict(current,status='stopped',updated_at=now(),error=str(exc)))
                    raise
