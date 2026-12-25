"""Real-data CUDA budget calibration, serialized against the synthetic grid."""
import argparse
import csv
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import subprocess
import time
from unittest.mock import patch
import zipfile

import torch

from libmoon.util.mtl import get_dataset
from scripts.audit_tabular_trial import audit_trial
from scripts.tabular_checkpoint import dataset_identity
from scripts.run_formal_evaluation import execution_lock
import scripts.tabular_trial as trial

ROOT=Path(__file__).resolve().parents[1]


def write(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def timed_call(function, name, records, synchronize):
    def wrapped(*args, **kwargs):
        synchronize(); start=time.perf_counter(); status='failed'
        try:
            result=function(*args,**kwargs);status='completed';return result
        finally:
            synchronize()
            records.append(dict(operation=name,status=status,seconds=time.perf_counter()-start))
    return wrapped


def storage(folder):
    folder=Path(folder)
    files=[p for p in folder.rglob('*') if p.is_file()]
    return dict(total_bytes=sum(p.stat().st_size for p in files),file_count=len(files),
                initial_checkpoint_bytes=sum(p.stat().st_size for p in (folder/'initial').rglob('*') if p.is_file()),
                epoch_bytes={p.name:sum(f.stat().st_size for f in p.rglob('*') if f.is_file())
                             for p in sorted(folder.glob('epoch-*'))})


def is_codex_desktop(name):
    parts=PureWindowsPath(name.strip()).parts
    return (len(parts)==6 and parts[0].lower()=='c:\\' and parts[1].lower()=='program files'
            and parts[2].lower()=='windowsapps' and parts[3].startswith('OpenAI.Codex_')
            and parts[3].endswith('__2p2nqsd0c76g0') and parts[4:]==('app','ChatGPT.exe'))


def cuda_processes(observations=None):
    result=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader,nounits'],
                          capture_output=True,text=True,check=True)
    rows=[]
    for row in csv.reader(result.stdout.splitlines(),skipinitialspace=True):
        if not row:continue
        if len(row)!=2 or not row[0].strip().isdigit():raise RuntimeError('Unrecognized NVIDIA process row')
        rows.append(dict(pid=int(row[0]),name=row[1].strip(),desktop=is_codex_desktop(row[1])))
    if observations is not None:observations.append(dict(time_unix=time.time(),processes=rows))
    return sorted({row['pid'] for row in rows if not row['desktop']})


def calibrate(output, *, epochs=2):
    if type(epochs) is not int or epochs<2:raise ValueError('At least two full epochs required')
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    observations=[]
    competitors=[pid for pid in cuda_processes(observations) if pid!=os.getpid()]
    if competitors:raise RuntimeError(f'Other CUDA compute processes present: {competitors}')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    design=json.loads((ROOT/'docs/evaluation_protocol.json').read_text())['tabular']
    preflight_path=ROOT/'docs/validation/tabular-data-preflight/data-preflight.json'
    preflight=json.loads(preflight_path.read_text())
    # Archive the actual implementation and configuration before training.
    sources=list((ROOT/'libmoon').rglob('*.py'))+list((ROOT/'libmoon/config').rglob('*.json'))
    sources+=list((ROOT/'scripts').glob('*tabular*.py'))+[ROOT/'docs/evaluation_protocol.json',preflight_path]
    hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    with zipfile.ZipFile(output/'source.zip','x',zipfile.ZIP_DEFLATED) as archive:
        for name in hashes:archive.write(ROOT/name,name)
    protocol=dict(role='real_data_budget_calibration_not_method_selection',seed=73,learning_rate=.001,
                  epochs=epochs,dtype='float32',device='cuda',deterministic=True,tf32=False,threads=1,
                  source_sha256=hashes,preflight_sha256=hashlib.sha256(preflight_path.read_bytes()).hexdigest(),
                  torch_version=torch.__version__,cuda_version=torch.version.cuda,gpu=torch.cuda.get_device_name(),
                  competitor_check='nvidia-smi compute PIDs before calibration and before/after each trial',
                  desktop_policy='Packaged OpenAI.Codex ChatGPT.exe may remain; all observed processes saved. Local desktop budget estimate, not isolated speed benchmark.',
                  audit_policy='complete_same_device_replay_measured_separately')
    digest=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    write(output/'protocol.json',protocol)
    warm=torch.ones((32,32),device='cuda',requires_grad=True)
    (warm@warm).sum().backward();torch.cuda.synchronize();del warm
    results=[]
    for name in ('adult','credit'):
        kwargs=dict(data_root=ROOT/'libmoon/problem/mtl/mtl_data')
        if name=='credit':kwargs['credit_features']='baseline'
        raw_path=kwargs['data_root']/name/f'{name}.csv'
        if hashlib.sha256(raw_path.read_bytes()).hexdigest()!=preflight['datasets'][name]['raw_csv_sha256']:
            raise ValueError('Raw data changed since preflight')
        train=get_dataset(name,type='train',**kwargs);val=get_dataset(name,type='val',**kwargs)
        for split,data in [('train',train),('val',val)]:
            if dataset_identity(data)!=preflight['datasets'][name]['splits'][split]['identity']:
                raise ValueError('Encoded data changed since preflight')
        for scheme in design['schemes']:
            if any(pid!=os.getpid() for pid in cuda_processes(observations)):raise RuntimeError('Concurrent CUDA computation detected')
            write(output/'gpu-process-observations.json',observations)
            config=dict(design,device='cuda',max_development_epochs=epochs)
            identity=dict(dataset=name,scheme=scheme,seed=73,learning_rate=.001,phase='calibration',protocol_digest=digest)
            folder=output/f'{name}-{scheme}';records=[]
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
            started=time.perf_counter()
            with ExitStack() as stack:
                for symbol,role in [('train_epoch','training_with_trace'),('evaluate_validation','validation_with_metrics'),('save_checkpoint','checkpoint_serialization')]:
                    stack.enter_context(patch.object(trial,symbol,timed_call(getattr(trial,symbol),role,records,torch.cuda.synchronize)))
                result=trial.run_trial(train,val,dataset_name=name,scheme=scheme,seed=73,learning_rate=.001,
                                       config=config,folder=folder,phase='calibration',protocol_digest=digest)
            torch.cuda.synchronize();wall=time.perf_counter()-started
            training_memory=dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
            write(output/f'{folder.name}-measurements.json',dict(wall_seconds=wall,operations=records,training_memory=training_memory))
            if result['status']!='completed':raise RuntimeError(f'Calibration trial failed: {folder.name}')
            competitors=[pid for pid in cuda_processes(observations) if pid!=os.getpid()]
            write(output/'gpu-process-observations.json',observations)
            if competitors:raise RuntimeError('Concurrent CUDA computation detected; timing unsuitable')
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();audit_started=time.perf_counter()
            audited=audit_trial(folder,train=train,validation=val,expected_identity=identity,expected_config=config,
                                device='cuda',replay_completed_training=True)
            torch.cuda.synchronize();audit_seconds=time.perf_counter()-audit_started
            record=dict(dataset=name,scheme=scheme,epochs=epochs,train_rows=len(train.x),validation_rows=len(val.x),
                        model_count=result['model_count'],wall_seconds=wall,audit_seconds=audit_seconds,
                        operation_seconds={role:sum(r['seconds'] for r in records if r['operation']==role)
                                           for role in ['training_with_trace','validation_with_metrics','checkpoint_serialization']},
                        training_memory=training_memory,audit_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        storage=storage(folder),audit=audited)
            write(output/f'{folder.name}-cost.json',record);results.append(record)
            print(f'{len(results)}/4 {folder.name}: run={wall:.2f}s audit={audit_seconds:.2f}s',flush=True)
    for name,sha in hashes.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha:raise ValueError('Source changed during calibration')
    summary=dict(status='calibration_completed',results=results,real_test_predictions=False,
                 interpretation='single local calibration; not a speed ranking or full-budget result',
                 development_trial_count=len(design['datasets'])*len(design['schemes'])*len(design['development_seeds'])*len(design['learning_rates']))
    write(output/'summary.json',summary)
    write(output/'manifest-sha256.json',{p.relative_to(output).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in output.rglob('*') if p.is_file()})
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'reports/tabular-real-cost-calibration')
    parser.add_argument('--epochs',type=int,default=2)
    parser.add_argument('--check-ready',action='store_true')
    args=parser.parse_args()
    try:
        # Holding the OS lock prevents a second formal-grid process from starting.
        with execution_lock(ROOT/'benchmarks/formal-synthetic-evaluation'):
            if args.check_ready:print('Synthetic execution lock available; readiness only, no training.')
            else:calibrate(args.output,epochs=args.epochs)
    except OSError as exc:
        if args.check_ready:parser.exit(2,f'Calibration unavailable: {exc}\n')
        raise
