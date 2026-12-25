"""Candidate epoch-boundary resume adapter for the frozen tabular trial.

Training/validation loop retained from tabular_trial.py to avoid editing frozen
source while experiments run. Not wired into the active formal dispatcher yet.
Unify the loops at the next protocol revision after equivalence validation.
"""
from pathlib import Path
import hashlib
import time
import traceback
import numpy as np
import torch
from libmoon.problem.mtl.objectives import BinaryCrossEntropyLoss,DEOHyperbolicTangentRelaxation
from scripts.tabular_training import initialized_network,train_epoch,parameter_digest
from scripts.tabular_validation import evaluate_validation
from scripts.tabular_checkpoint import dataset_identity,save_checkpoint
from scripts.tabular_resume_state import prepare_resume
from scripts.benchmark_vlmop1 import write_json,config_digest


def save_batches(path,batches):
    if not batches:return
    np.savez_compressed(path,row_indices=np.concatenate([b['row_indices'] for b in batches]),
                        batch_rows=np.array([len(b['row_indices']) for b in batches]),
                        preferences=np.stack([b['preference'] for b in batches]),
                        objectives=np.stack([b['objectives'] for b in batches]),
                        scalar_losses=np.array([b['scalar_loss'] for b in batches]))


def resume_trial(train,val,*,dataset_name,scheme,seed,learning_rate,config,folder,phase,protocol_digest,source,reason):
    if phase not in {'calibration','development'}:raise ValueError('This worker never performs final test evaluation')
    if phase=='development' and seed not in config['development_seeds']:raise ValueError('Development seed required')
    if phase=='calibration' and seed in config['development_seeds']+config['evaluation_seeds']:
        raise ValueError('Calibration seed must be separate')
    if train.split!='train' or val.split!='val':raise ValueError('Only train and validation data are accepted')
    if set(np.asarray(train.row_indices)) & set(np.asarray(val.row_indices)):raise ValueError('Train/validation rows overlap')
    if train.x.shape[1]!=val.x.shape[1] or list(train.feature_names)!=list(val.feature_names):raise ValueError('Feature recipes differ')
    if config['dtype']!='float32' or config['architecture']!='existing_full_M1_rank5':raise ValueError('Full float32 M1/rank-5 required')
    if config['scalarization']!='max(f_i/p_i)' or config['random_preference_distribution']!='Dirichlet(1,1)':raise ValueError('Unsupported training rule')
    if config['training_objectives']!=['binary_cross_entropy','legacy_weighted_deo_surrogate']:raise ValueError('Unsupported objectives')
    if config['selection_split']!='val' or config['prediction_threshold']!=.5 or config['selection_hv_ref']!=[1.,1.]:raise ValueError('Unsupported selection rule')
    if learning_rate not in config['learning_rates'] or scheme not in config['schemes'] or scheme not in {'preference_conditioned','independent_fixed_preference_bank'}:raise ValueError('Unplanned training configuration')
    preferences=np.array([[p,1-p] for p in config['preference_first_coordinates']])
    if preferences.ndim!=2 or preferences.shape[1]!=2 or not len(preferences) or np.any(preferences<=0) or not np.isfinite(preferences).all():raise ValueError('Invalid preferences')
    size=config['batch_size'];epochs=config['max_development_epochs']
    if type(size) is not int or size<1 or type(epochs) is not int or epochs<1:raise ValueError('Positive batch size and epoch budget required')
    count=1 if scheme=='preference_conditioned' else len(preferences)
    started=time.perf_counter()
    data={'train':dataset_identity(train),'val':dataset_identity(val)}
    folder=Path(folder)
    identity=dict(dataset=dataset_name,scheme=scheme,seed=seed,learning_rate=learning_rate,phase=phase,protocol_digest=protocol_digest)
    models,optimizers,records,updates,examples,forward_examples=prepare_resume(
        source,folder,train=train,validation=val,identity=identity,config=config,data=data,reason=reason)
    checkpoints=dict(seed=seed,batch_size=size,scheme=scheme,preferences=preferences.tolist(),data_identity=data,protocol_digest=protocol_digest)
    objectives=[BinaryCrossEntropyLoss(),DEOHyperbolicTangentRelaxation()]
    completed_epochs=len(records)
    tick=time.perf_counter();active_batches=[];active_model=None;epoch=0
    try:
        for epoch in range(completed_epochs+1,epochs+1):
            current=folder/f'epoch-{epoch:03d}';current.mkdir()
            for index,(model,opt) in enumerate(zip(models,optimizers)):
                active_batches=[];active_model=index
                trace=train_epoch(model,opt,train,objectives,seed=seed,epoch=epoch-1,batch_size=size,
                                  fixed_preference=preferences[index] if scheme=='independent_fixed_preference_bank' else None,on_batch=active_batches.append)
                save_batches(current/f'train-{index:02d}.npz',active_batches)
                updates+=trace['optimizer_updates'];examples+=trace['training_examples'];active_batches=[]
            validation=evaluate_validation(models,val,preferences,batch_size=size)
            forward_examples+=validation['validation_forward_examples']
            np.savez_compressed(current/'validation.npz',**{k:validation[k] for k in ['logits','labels','sensitive','row_indices','preferences']})
            write_json(current/'validation-metrics.json',{k:v for k,v in validation.items() if k not in ['logits','labels','sensitive','row_indices','preferences']})
            save_checkpoint(current/'checkpoint',models,optimizers,epoch_completed=epoch,**checkpoints)
            record=dict(identity,epoch=epoch,split='val',status='completed' if validation['selection_status']=='valid' else 'invalid_validation',
                        selection_hv=validation['selection_hv'],mean_bce=validation['mean_bce'])
            write_json(current/'record.json',record);records.append(record);completed_epochs=epoch
        status='completed'
    except Exception as exc:
        status='nonfinite' if isinstance(exc,FloatingPointError) else 'algorithm_error'
        (folder/'error.log').write_text(traceback.format_exc(),encoding='utf-8')
        if active_batches:
            save_batches(folder/'partial-training.npz',active_batches)
            updates+=len(active_batches);examples+=sum(len(b['row_indices']) for b in active_batches)
        write_json(folder/'failure.json',dict(epoch=epoch,model_index=active_model,error_type=type(exc).__name__,error=str(exc)))
        for pending in range(completed_epochs+1,epochs+1):
            records.append(dict(identity,epoch=pending,split='val',status=status if pending==epoch else 'not_run_after_failure',
                                selection_hv=None,mean_bce=None))
    if config['device']=='cuda':torch.cuda.synchronize()
    result=dict(identity,run_id=config_digest(identity)[:24],status=status,completed_epochs=completed_epochs,
                model_count=count,trainable_parameters=sum(p.numel() for model in models for p in model.parameters()),
                completed_optimizer_updates=updates,completed_training_examples=examples,validation_forward_examples=forward_examples,
                validation_records=records)
    result['artifacts']={p.relative_to(folder).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob('*') if p.is_file()}
    result.update(setup_seconds=None,elapsed_with_validation_and_io=None,
                  total_seconds_before_result_write=None,
                  resumed_segment_setup_seconds=tick-started,
                  resumed_segment_elapsed_with_validation_and_io=time.perf_counter()-tick,
                  timing_incomplete_due_to_interruption=True)
    write_json(folder/'result.json',result)
    return result
