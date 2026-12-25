"""Train final seeds for a fixed selected budget, with no validation/test inference."""
from pathlib import Path
import hashlib
import json
import time
import traceback

import numpy as np
import torch

from libmoon.problem.mtl.objectives import BinaryCrossEntropyLoss, DEOHyperbolicTangentRelaxation
from scripts.audit_tabular_training import audit_trace
from scripts.audit_tabular_trajectory import audit_epoch_trajectory
from scripts.benchmark_vlmop1 import write_json
from scripts.prepare_formal_evaluation import digest
from scripts.tabular_checkpoint import dataset_identity, restore_checkpoint, save_checkpoint
from scripts.tabular_training import initialized_network, parameter_digest, train_epoch
from scripts.tabular_trial import save_batches


def selected_job(plan, job_id):
    if digest({k:v for k,v in plan.items() if k!='preparation_digest'}) != plan['preparation_digest']:
        raise ValueError('Preparation identity mismatch')
    jobs=[j for j in plan['jobs'] if j['job_id']==job_id]
    if len(jobs)!=1:raise ValueError('Unique prepared final job required')
    job=jobs[0];config=plan['config']
    selected=[s for s in plan['selections'] if (s['dataset'],s['scheme'])==(job['dataset'],job['scheme'])]
    if len(selected)!=1 or selected[0]['status']!='selected' or job['status']!='planned_not_executed':
        raise ValueError('Development selection did not authorize this job')
    identity={k:job[k] for k in ['phase','dataset','scheme','seed','learning_rate','epochs','development_protocol_digest']}
    if digest(identity)[:24]!=job_id or job['phase']!='evaluation' or job['development_protocol_digest']!=plan['development_protocol_digest']:
        raise ValueError('Final job identity mismatch')
    if job['seed'] not in config['evaluation_seeds'] or job['seed'] in config['development_seeds']+[0,1,2,73]:
        raise ValueError('Independent final seed required')
    if job['learning_rate']!=selected[0]['learning_rate'] or job['epochs']!=selected[0]['epoch']:
        raise ValueError('Final budget differs from joint development selection')
    if type(job['epochs']) is not int or not 1<=job['epochs']<=config['max_development_epochs'] or job['learning_rate'] not in config['learning_rates']:
        raise ValueError('Invalid selected final budget')
    if config['dtype']!='float32' or config['architecture']!='existing_full_M1_rank5' or config['scalarization']!='max(f_i/p_i)' or config['random_preference_distribution']!='Dirichlet(1,1)' or config['training_objectives']!=['binary_cross_entropy','legacy_weighted_deo_surrogate']:
        raise ValueError('Unsupported final training design')
    count=1 if job['scheme']=='preference_conditioned' else len(config['preference_first_coordinates']) if job['scheme']=='independent_fixed_preference_bank' else None
    if job['model_count']!=count or count is None:raise ValueError('Full selected model bank required')
    return job,config


def data_pair(train,val):
    if train.split!='train' or val.split!='val' or set(train.row_indices)&set(val.row_indices):
        raise ValueError('Disjoint train/validation data required; test is never accepted')
    if list(train.feature_names)!=list(val.feature_names) or train.x.shape[1]!=val.x.shape[1]:
        raise ValueError('Feature identities differ')
    return {'train':dataset_identity(train),'val':dataset_identity(val)}


def train_final(plan,job_id,folder,*,train,validation,protocol_digest):
    job,config=selected_job(plan,job_id);data=data_pair(train,validation)
    prefs=[[p,1-p] for p in config['preference_first_coordinates']]
    identity=dict(dataset=job['dataset'],scheme=job['scheme'],seed=job['seed'],learning_rate=job['learning_rate'],
                  phase='evaluation',protocol_digest=protocol_digest)
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    write_json(folder/'started.json',dict(identity,job_id=job_id,plan_digest=plan['preparation_digest'],
                                        fixed_epochs=job['epochs'],config=config,data_identity=data))
    models=[initialized_network(train.x.shape[1],job['seed'],config['device']) for _ in range(job['model_count'])]
    optimizers=[torch.optim.Adam(m.parameters(),lr=job['learning_rate']) for m in models]
    args=dict(seed=job['seed'],batch_size=config['batch_size'],scheme=job['scheme'],preferences=prefs,
              data_identity=data,protocol_digest=protocol_digest)
    save_checkpoint(folder/'initial',models,optimizers,epoch_completed=0,**args)
    objectives=[BinaryCrossEntropyLoss(),DEOHyperbolicTangentRelaxation()]
    completed=0;updates=0;examples=0;epoch=0;index=0;active=[]
    try:
        for epoch in range(1,job['epochs']+1):
            current=folder/f'epoch-{epoch:03d}';current.mkdir()
            for index,(model,optimizer) in enumerate(zip(models,optimizers)):
                active=[]
                trace=train_epoch(model,optimizer,train,objectives,seed=job['seed'],epoch=epoch-1,
                                  batch_size=config['batch_size'],fixed_preference=prefs[index] if job['scheme']=='independent_fixed_preference_bank' else None,
                                  on_batch=active.append)
                save_batches(current/f'train-{index:02d}.npz',active)
                updates+=trace['optimizer_updates'];examples+=trace['training_examples'];active=[]
            save_checkpoint(current/'checkpoint',models,optimizers,epoch_completed=epoch,**args)
            write_json(current/'record.json',dict(identity,epoch=epoch,status='completed',training_only=True))
            completed=epoch
        status='completed'
    except Exception as exc:
        status='nonfinite' if isinstance(exc,FloatingPointError) else 'algorithm_error'
        (folder/'error.log').write_text(traceback.format_exc(),encoding='utf-8')
        if active:
            save_batches(folder/'partial-training.npz',active)
            updates+=len(active);examples+=sum(len(b['row_indices']) for b in active)
        write_json(folder/'failure.json',dict(epoch=epoch,model_index=index,error_type=type(exc).__name__,error=str(exc)))
    if config['device']=='cuda':torch.cuda.synchronize()
    result=dict(identity,job_id=job_id,plan_digest=plan['preparation_digest'],status=status,
                requested_epochs=job['epochs'],completed_epochs=completed,model_count=job['model_count'],
                completed_optimizer_updates=updates,completed_training_examples=examples,
                validation_forward_examples=0,test_forward_examples=0,elapsed_with_io=time.perf_counter()-started,
                artifacts={p.relative_to(folder).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob('*') if p.is_file()})
    write_json(folder/'result.json',result)
    return result


def audit_final_training(plan,job_id,folder,*,train,validation,protocol_digest,device='cpu'):
    job,config=selected_job(plan,job_id);data=data_pair(train,validation);folder=Path(folder)
    def read(path):return json.loads(path.read_text())
    result=read(folder/'result.json');started=read(folder/'started.json')
    identity=dict(dataset=job['dataset'],scheme=job['scheme'],seed=job['seed'],learning_rate=job['learning_rate'],phase='evaluation',protocol_digest=protocol_digest)
    for key,value in dict(identity,job_id=job_id,plan_digest=plan['preparation_digest']).items():
        if result.get(key)!=value or started.get(key)!=value:raise ValueError('Final training identity mismatch')
    if started['data_identity']!=data or started['config']!=config or started['fixed_epochs']!=job['epochs'] or result['requested_epochs']!=job['epochs'] or result['model_count']!=job['model_count']:
        raise ValueError('Training configuration/data mismatch')
    files={p.relative_to(folder).as_posix():p for p in folder.rglob('*') if p.is_file() and p!=folder/'result.json'}
    if set(files)!=set(result['artifacts']) or any(hashlib.sha256(p.read_bytes()).hexdigest()!=result['artifacts'][name] for name,p in files.items()):
        raise ValueError('Final training artifact integrity mismatch')
    if result['validation_forward_examples']!=0 or result['test_forward_examples']!=0:
        raise ValueError('Final training must not perform validation/test inference')
    prefs=[[p,1-p] for p in config['preference_first_coordinates']]
    expected=dict(seed=job['seed'],batch_size=config['batch_size'],scheme=job['scheme'],preferences=prefs,
                  learning_rate=job['learning_rate'],epoch_completed=0)
    models,optimizers,_=restore_checkpoint(folder/'initial',expected_protocol_digest=protocol_digest,
                                          expected_data_identity=data,expected_training=expected,device=device)
    initial=parameter_digest(initialized_network(train.x.shape[1],job['seed'],device))
    if any(parameter_digest(m)!=initial for m in models) or any(o.state for o in optimizers):
        raise ValueError('Initial model/Adam differs from seed')
    complete=result['completed_epochs'];failed=result['status']!='completed'
    if type(complete) is not int or not 0<=complete<=job['epochs'] or result['status'] not in {'completed','algorithm_error','nonfinite'}:
        raise ValueError('Invalid terminal state')
    if not failed and complete!=job['epochs']:raise ValueError('Final epoch budget incomplete')
    failure=read(folder/'failure.json') if failed else None
    if failed and (failure['epoch']!=complete+1 or complete==job['epochs'] or not (folder/'error.log').is_file()):
        raise ValueError('Invalid failure prefix')
    if failed and (type(failure['model_index']) is not int or not 0<=failure['model_index']<job['model_count']):
        raise ValueError('Invalid failure model index')
    if not failed and ((folder/'failure.json').exists() or (folder/'error.log').exists()):
        raise ValueError('Completed result contains failure artifacts')
    last=complete+int(failed)
    if {p.name for p in folder.glob('epoch-*')}!={f'epoch-{e:03d}' for e in range(1,last+1)}:
        raise ValueError('Epoch directory coverage mismatch')
    updates=0;examples=0;trajectories=[]
    for epoch in range(1,last+1):
        current=folder/f'epoch-{epoch:03d}'
        traces=sorted(current.glob('train-*.npz'))
        if [p.name for p in traces]!=[f'train-{i:02d}.npz' for i in range(len(traces))] or len(traces)>job['model_count'] or (epoch<=complete and len(traces)!=job['model_count']):
            raise ValueError('Model training trace coverage mismatch')
        if epoch>complete and len(traces) not in {failure['model_index'],failure['model_index']+1}:
            raise ValueError('Failed trace prefix inconsistent')
        for index,path in enumerate(traces):
            checked=audit_trace(path,row_indices=train.row_indices,seed=job['seed'],epoch=epoch-1,batch_size=config['batch_size'],
                                fixed_preference=prefs[index] if job['scheme']=='independent_fixed_preference_bank' else None)
            updates+=checked['completed_optimizer_updates'];examples+=checked['completed_training_examples']
        if epoch<=complete:
            if read(current/'record.json')!=dict(identity,epoch=epoch,status='completed',training_only=True):raise ValueError('Epoch record mismatch')
            trajectories.append(audit_epoch_trajectory(folder,train=train,validation=validation,expected_protocol_digest=protocol_digest,
                                expected_training=dict(expected,epoch_completed=epoch),device=device))
    prefix=folder/'partial-training.npz'
    if prefix.exists():
        if not failed or (folder/f'epoch-{last:03d}'/f'train-{failure["model_index"]:02d}.npz').exists():
            raise ValueError('Partial trace duplicates completed model')
        index=failure['model_index']
        if type(index) is not int or not 0<=index<job['model_count']:raise ValueError('Invalid failed model')
        checked=audit_trace(prefix,row_indices=train.row_indices,seed=job['seed'],epoch=last-1,batch_size=config['batch_size'],partial=True,
                            fixed_preference=prefs[index] if job['scheme']=='independent_fixed_preference_bank' else None)
        updates+=checked['completed_optimizer_updates'];examples+=checked['completed_training_examples']
    if updates!=result['completed_optimizer_updates'] or examples!=result['completed_training_examples']:
        raise ValueError('Training counters mismatch')
    return dict(status='partial_training_evidence_validated' if failed else 'final_training_verified',
                completed_epochs=complete,completed_optimizer_updates=updates,completed_training_examples=examples,
                completed_epoch_trajectory_audits=trajectories,full_trajectory_verified=not failed,
                failed_prefix_trajectory_verified=False,test_predictions_executed=False)
