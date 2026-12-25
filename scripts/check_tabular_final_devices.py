"""Run four synthetic-fixture final pipelines; CUDA requires the shared GPU lock."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import torch

from scripts.benchmark_vlmop1 import write_json
from scripts.prepare_formal_evaluation import digest
from scripts.prepare_tabular_evaluation import build_plan
from scripts.run_formal_evaluation import execution_lock
from scripts.run_tabular_development import ROOT, check_gpu, configure_cuda
from scripts.tabular_checkpoint import dataset_identity
from scripts.tabular_final_pipeline import execute_selected_trial
from scripts.run_tabular_development_shared_gpu import observe_shared_gpu


def fixture(dimension):
    rng=torch.Generator().manual_seed(dimension)
    train=SimpleNamespace(split='train',x=torch.randn(16,dimension,generator=rng),
                          y=torch.tensor([0,1]*8),s=torch.tensor([0,0,1,1]*4),
                          row_indices=np.arange(16),feature_names=[f'f{i}' for i in range(dimension)])
    val=copy.copy(train);val.split='val';val.row_indices=np.arange(16)+100;val.x=torch.randn(16,dimension,generator=rng)
    test=copy.copy(train);test.split='test';test.row_indices=np.arange(16)+200;test.x=torch.randn(16,dimension,generator=rng)
    return train,val,test


def check(output, device='cuda', *, allow_shared_gpu=False):
    if allow_shared_gpu and device != 'cuda':
        raise ValueError('Shared GPU mode requires CUDA')
    if device=='cuda':configure_cuda()
    elif device=='cpu':
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    else:raise ValueError('Explicit cpu or cuda required')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    base=json.loads((ROOT/'docs/evaluation_protocol.json').read_text())['tabular']
    paths=list((ROOT/'libmoon').rglob('*.py'))+list((ROOT/'scripts').glob('*.py'))+[ROOT/'docs/evaluation_protocol.json']
    hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    write_json(output/'source-sha256.json',hashes)
    with zipfile.ZipFile(output/'source.zip','x',zipfile.ZIP_DEFLATED) as archive:
        for name in hashes:archive.write(ROOT/name,name)
    results=[]
    for dimension in (87,88):
        train,val,test=fixture(dimension)
        for scheme in base['schemes']:
            if device=='cuda':
                (observe_shared_gpu if allow_shared_gpu else check_gpu)(output)
            config=dict(base,device=device,batch_size=7,max_development_epochs=2,
                        datasets=[{'id':f'fixture-{dimension}'}],schemes=[scheme])
            development=dict(config=config,role='synthetic_fixture_not_real_development')
            selected=[dict(dataset=f'fixture-{dimension}',scheme=scheme,status='selected',learning_rate=.001,epoch=2)]
            plan=build_plan(development,selected)
            plan['fixture_only']=True;plan['preparation_digest']=digest(plan)
            job=plan['jobs'][0];folder=output/f'dim{dimension}-{scheme}'
            result=execute_selected_trial(plan,job['job_id'],folder,train=train,validation=val,
                                          load_test=lambda:test,expected_test_identity=dataset_identity(test),
                                          protocol_digest=digest(dict(plan_digest=plan['preparation_digest'],source_sha256=hashes)),device=device)
            if result['status']!='completed':raise ValueError('Fixture final pipeline failed')
            audit=json.loads((folder/'training-audit.json').read_text())['audit']
            if not audit['full_trajectory_verified'] or audit['completed_epochs']!=2:raise ValueError('Two exact trajectory replays required')
            results.append(dict(dimension=dimension,scheme=scheme,device=device,model_count=result['model_count'],
                                full_trajectory_verified=True,cpu_replay=result['cpu_prediction_replay'],
                                result_sha256=hashlib.sha256((folder/'result.json').read_bytes()).hexdigest()))
            print(f'{len(results)}/4 dim{dimension} {scheme}: full replay and test metrics passed',flush=True)
    if any(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=wanted for name,wanted in hashes.items()):
        raise ValueError('Source changed during validation')
    summary=dict(status='passed',device=device,cases=results,real_data_used=False,real_evaluation_executed=False,
                 torch_version=torch.__version__,cuda_version=torch.version.cuda,
                 gpu=torch.cuda.get_device_name() if device=='cuda' else None,
                 max_cpu_replay_logit_error=max(r['cpu_replay']['max_absolute_logit_error'] for r in results),
                 total_cpu_replay_class_changes=sum(r['cpu_replay']['threshold_class_changes'] for r in results),
                 timing_claim=False,
                 gpu_execution_policy=('shared_gpu_quality_only' if allow_shared_gpu else
                                       'exclusive_process_check' if device=='cuda' else 'cpu'))
    write_json(output/'summary.json',summary)
    write_json(output/'manifest-sha256.json',{p.relative_to(output).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                                            for p in output.rglob('*') if p.is_file()})
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'reports/tabular-final-cuda-correctness')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--allow-shared-gpu',action='store_true')
    args=parser.parse_args()
    if args.device=='cuda':
        with execution_lock(ROOT/'benchmarks/formal-synthetic-evaluation'):
            check(args.output,args.device,allow_shared_gpu=args.allow_shared_gpu)
    else:
        check(args.output,args.device,allow_shared_gpu=args.allow_shared_gpu)
