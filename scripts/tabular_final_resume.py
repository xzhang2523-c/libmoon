"""Resume a fixed-budget final training stage at a committed epoch boundary."""
import hashlib
from pathlib import Path
import shutil
import time
import traceback

import torch

from scripts.tabular_final_training import selected_job, data_pair
from scripts.tabular_resume_state import checkpoint_integrity, inventory, read
from scripts.tabular_checkpoint import restore_checkpoint, save_checkpoint
from scripts.tabular_training import train_epoch
from scripts.tabular_trial import save_batches
from scripts.audit_tabular_training import audit_trace
from scripts.benchmark_vlmop1 import write_json
from libmoon.problem.mtl.objectives import BinaryCrossEntropyLoss, DEOHyperbolicTangentRelaxation


def resume_final(plan, job_id, folder, *, train, validation, protocol_digest, source, reason):
    job, config = selected_job(plan,job_id); data=data_pair(train,validation)
    folder=Path(folder).resolve(); source=Path(source).resolve(); started=time.perf_counter()
    if not reason.strip() or folder.exists() or not source.is_dir() or folder.is_relative_to(source) or source.is_relative_to(folder):
        raise ValueError('Named interruption and separate new destination required')
    if any((source/n).exists() for n in ('result.json','failure.json','error.log')):
        raise ValueError('Terminal or algorithm-failure training cannot be resumed')
    identity=dict(dataset=job['dataset'],scheme=job['scheme'],seed=job['seed'],learning_rate=job['learning_rate'],
                  phase='evaluation',protocol_digest=protocol_digest)
    wanted=dict(identity,job_id=job_id,plan_digest=plan['preparation_digest'],fixed_epochs=job['epochs'],config=config,data_identity=data)
    if read(source/'started.json')!=wanted:
        raise ValueError('Final resume identity/configuration/data mismatch')
    source_hashes=inventory(source); prefs=[[p,1-p] for p in config['preference_first_coordinates']]
    expected=dict(seed=job['seed'],epoch_completed=0,batch_size=config['batch_size'],scheme=job['scheme'],
                  preferences=prefs,learning_rate=job['learning_rate'])
    checkpoint_integrity(source/'initial',expected,data,protocol_digest)
    dirs=sorted(p.name for p in source.glob('epoch-*'))
    if dirs!=[f'epoch-{i:03d}' for i in range(1,len(dirs)+1)] or len(dirs)>job['epochs']:
        raise ValueError('Noncontiguous or unexpected final epochs')
    completed=0;updates=0;examples=0
    for epoch in range(1,len(dirs)+1):
        current=source/f'epoch-{epoch:03d}'
        if not (current/'record.json').exists():
            if epoch!=len(dirs):raise ValueError('Uncommitted epoch inside prefix')
            break
        if read(current/'record.json')!=dict(identity,epoch=epoch,status='completed',training_only=True):
            raise ValueError('Final epoch record mismatch')
        expected['epoch_completed']=epoch
        checkpoint_integrity(current/'checkpoint',expected,data,protocol_digest)
        names={'checkpoint','record.json'}|{f'train-{i:02d}.npz' for i in range(job['model_count'])}
        if {p.name for p in current.iterdir()}!=names:raise ValueError('Final epoch inventory mismatch')
        for index in range(job['model_count']):
            checked=audit_trace(current/f'train-{index:02d}.npz',row_indices=train.row_indices,
                seed=job['seed'],epoch=epoch-1,batch_size=config['batch_size'],
                fixed_preference=prefs[index] if job['scheme']=='independent_fixed_preference_bank' else None)
            updates+=checked['completed_optimizer_updates'];examples+=checked['completed_training_examples']
        completed=epoch
    expected['epoch_completed']=completed
    checkpoint=source/f'epoch-{completed:03d}'/'checkpoint' if completed else source/'initial'
    models,optimizers,_=restore_checkpoint(checkpoint,expected_protocol_digest=protocol_digest,
        expected_data_identity=data,expected_training=expected,device=config['device'])
    folder.mkdir(parents=True,exist_ok=False)
    shutil.copy2(source/'started.json',folder/'started.json');shutil.copytree(source/'initial',folder/'initial')
    for epoch in range(1,completed+1):shutil.copytree(source/f'epoch-{epoch:03d}',folder/f'epoch-{epoch:03d}')
    if any(source_hashes.get(n)!=h for n,h in inventory(folder).items()):raise ValueError('Source changed during copy')
    write_json(folder/'resume.json',dict(source=str(source),source_sha256=source_hashes,reason=reason,
        resumed_after_epoch=completed,prior_elapsed_seconds=None,discarded_partial_compute='unknown'))
    checkpoint_args=dict(seed=job['seed'],batch_size=config['batch_size'],scheme=job['scheme'],preferences=prefs,
                         data_identity=data,protocol_digest=protocol_digest)
    objectives=[BinaryCrossEntropyLoss(),DEOHyperbolicTangentRelaxation()]
    epoch=completed;index=0;active=[]
    try:
        for epoch in range(completed+1,job['epochs']+1):
            current=folder/f'epoch-{epoch:03d}';current.mkdir()
            for index,(model,optimizer) in enumerate(zip(models,optimizers)):
                active=[]
                trace=train_epoch(model,optimizer,train,objectives,seed=job['seed'],epoch=epoch-1,
                    batch_size=config['batch_size'],fixed_preference=prefs[index] if job['scheme']=='independent_fixed_preference_bank' else None,
                    on_batch=active.append)
                save_batches(current/f'train-{index:02d}.npz',active)
                updates+=trace['optimizer_updates'];examples+=trace['training_examples'];active=[]
            save_checkpoint(current/'checkpoint',models,optimizers,epoch_completed=epoch,**checkpoint_args)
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
        completed_optimizer_updates=updates,completed_training_examples=examples,validation_forward_examples=0,
        test_forward_examples=0,elapsed_with_io=None,resumed_segment_elapsed_with_io=time.perf_counter()-started,
        artifacts={p.relative_to(folder).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob('*') if p.is_file()})
    write_json(folder/'result.json',result);return result
