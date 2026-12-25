"""Independent FairGrad extension of the fixed CIFAR20 application.

Keeps the original four-method formal guard unchanged. Epoch transactions reuse
the qualified A100 route: paired input checks, full-state recovery, fixed final
validation and exclusive final model export. Official test is never read here.
"""
import os
from pathlib import Path
import sys
import time
import traceback
import uuid
import json

import numpy as np
import torch

from libmoon.model.cifar100_runner import (
    _now, _read, _digest, _write, _lock, _same, _milestone, work_accounting,
    validate_run_config, fixed_final_roster,
)
from libmoon.model.cifar100_training import CIFAR100Trainer, tensor_digest, canonical_method
from libmoon.model.cifar100_predictor import evaluate_cifar100, save_cifar100_bundle, CIFAR100Predictor
from libmoon.problem.mtl.loaders.cifar100_loader import CIFAR100Tasks, file_digest

STUDY_ID='libmoon.cifar100.fairgrad_extension.v1'


def validate_fairgrad_config(config):
    if config.get('method')!='fairgrad':raise ValueError('Independent runner accepts FairGrad only')
    if config.get('study_id')!=STUDY_ID:raise ValueError('Missing FairGrad extension identity')
    # Reuse structural checks without weakening the old four-method formal guard.
    validate_run_config(dict(config,formal_training=False))
    if config['formal_training']:
        if config.get('formal_training_authorized') is not True:raise ValueError('Formal execution is not authorized')
        if (config['seed'] not in (10,11,12) or config['epochs']!=100 or config['per_task_batch']!=10
            or config['milestone_epochs']!=[25,50,75,100] or config['validation_epochs']!=[25,50,75,100]):
            raise ValueError('FairGrad formal extension configuration mismatch')
        if not isinstance(config.get('paired_inputs_sha256'),str) or len(config['paired_inputs_sha256'])!=64:
            raise ValueError('FairGrad formal requires the original paired inputs')
    return json.loads(json.dumps(config,allow_nan=False))


def fixed_fairgrad_roster(run_roots,output):
    expected=[dict(id=f'cifar20-fairgrad-seed{seed}',method='fairgrad',seed=seed,epochs=100) for seed in (10,11,12)]
    if len(run_roots)!=3:raise ValueError('FairGrad extension requires exactly three final models')
    for root in run_roots:
        spec=_read(Path(root)/'RUN.json')['config']
        validate_fairgrad_config(spec)
        if not spec['formal_training']:raise ValueError('Final FairGrad roster requires formal training')
    return fixed_final_roster(run_roots,output,expected_runs=expected)


def _runtime(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.enabled=True;torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if torch.device(device).type=='cuda' and os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise ValueError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA startup')


def run_fairgrad(config, data_root, output, *, pairing_manifest=None, device='cpu', resume=False,
                 trainer_factory=None, datasets=None, on_update=None, on_epoch_committed=None):
    """Run to the configured final epoch, with explicit manual resume only.

    Injection hooks/datasets are for engineering fixtures and rejected in formal
    mode. No test dataset is loaded and no subprocess/deadline is introduced.
    """
    config=validate_fairgrad_config(config);root=Path(output)
    if config['formal_training'] and torch.device(device).type!='cuda':
        raise ValueError('Formal FairGrad training requires CUDA')
    pairing=None
    if config.get('paired_inputs_sha256'):
        if pairing_manifest is None:raise ValueError('Provide the bound pairing manifest')
        paired_path=Path(pairing_manifest)
        if file_digest(paired_path)!=config['paired_inputs_sha256']: raise ValueError('Paired input binding mismatch')
        pairing=_read(paired_path)[str(config['seed'])]
    elif config['formal_training']: raise ValueError('Formal FairGrad requires bound paired inputs')
    if config['formal_training'] and (trainer_factory is not None or datasets is not None or on_update is not None or on_epoch_committed is not None):
        raise ValueError('Formal execution requires canonical data, model and logging')
    _runtime(device)
    train,val = datasets if datasets is not None else (CIFAR100Tasks(data_root,'train'),CIFAR100Tasks(data_root,'val'))
    if train.split!='train' or val.split!='val': raise ValueError('Runner uses train and validation only')
    if config['formal_training'] and (len(train)!=45000 or len(val)!=5000 or train.metadata['split_seed']!=20261019):
        raise ValueError('Formal data split mismatch')
    if pairing and train.identity!=pairing['train_identity']: raise ValueError('Paired train identity mismatch')
    spec=dict(config=config,train_identity=train.identity,validation_identity=val.identity)
    context=dict(run_spec_sha256=_digest(spec),data_identity=train.identity)
    root.mkdir(parents=True,exist_ok=resume)
    with _lock(root):
        if resume:
            if _read(root/'RUN.json')!=spec: raise ValueError('Resume specification mismatch')
            if (root/'RESULT.json').exists():
                result=_read(root/'RESULT.json')
                if file_digest(root/'model_bundle/weights.pt')!=result['bundle_weights_sha256'] or file_digest(root/'model_bundle/metadata.json')!=result['bundle_metadata_sha256']:
                    raise ValueError('Completed bundle hash mismatch')
                return result
        else:
            _write(root/'RUN.json',spec)
            (root/'attempts').mkdir();(root/'boundaries').mkdir();(root/'milestones').mkdir()
        trainer=(trainer_factory() if trainer_factory else CIFAR100Trainer(config['method'],config['seed'],device=device,per_task_batch=config['per_task_batch']))
        if trainer.method!=canonical_method(config['method']) or trainer.seed!=config['seed'] or trainer.per_task_batch!=config['per_task_batch'] or trainer.config()['fairgrad']['alpha']!=1.0:
            raise ValueError('Trainer/config mismatch')
        attempt=uuid.uuid4().hex
        updates_path=root/'attempts'/f'{attempt}.updates.jsonl'
        _write(root/'attempts'/f'{attempt}.start.json',dict(at=_now(),pid=os.getpid(),resume=resume,device=str(device),
            python=sys.executable,torch=str(torch.__version__),wall_time_limit=None))
        started=time.perf_counter();completed_before=0
        try:
            if resume:
                current=_read(root/'CURRENT.json');checkpoint=root/current['checkpoint']
                if file_digest(checkpoint)!=current['checkpoint_sha256']: raise ValueError('Recovery checkpoint hash mismatch')
                trainer.load_checkpoint(checkpoint,expected_context=context)
                restored=torch.load(checkpoint,map_location='cpu',weights_only=True)
                if not _same(restored,trainer.state_dict(context)): raise ValueError('Full-state restore mismatch')
                _write(root/'attempts'/f'{attempt}.restore.json',dict(status='bitwise_full_state_restore',source=current,
                    completed_epochs=trainer.completed_epochs,global_updates=trainer.global_updates))
                completed_before=trainer.global_updates
            else:
                if pairing:
                    initial_path=paired_path.parent/'initial'/f"seed{config['seed']}.pt"
                    if file_digest(initial_path)!=pairing['initial_sha256']: raise ValueError('Initial weights file mismatch')
                    trainer.model.load_state_dict(torch.load(initial_path,map_location='cpu',weights_only=True),strict=True)
                    if tensor_digest(trainer.model.state_dict())!=pairing['model_digest']: raise ValueError('Paired model mismatch')
                trainer.save_checkpoint(root/'initial-state.pt',context=context)
                torch.save(trainer.state_dict(context)['model_state'],root/'initial_weights.pt')
                _write(root/'INITIALIZATION.json',dict(model_digest=tensor_digest(trainer.model.state_dict()),config=trainer.config(),context=context))
                current=dict(epoch=0,checkpoint='initial-state.pt',checkpoint_sha256=file_digest(root/'initial-state.pt'),boundary=None)
                _write(root/'CURRENT.json',current)
            with updates_path.open('x',encoding='utf-8') as log:
                def event(value):
                    log.write(json.dumps(dict(value,attempt=attempt,observed_at=_now()),allow_nan=False)+'\n');log.flush()
                    if value['global_update']%10==0: os.fsync(log.fileno())
                    if value['global_update']==1 and torch.device(device).type=='cuda':
                        torch.cuda.synchronize()
                        first=dict(event='FIRST_REAL_CUDA_UPDATE',run_id=config['run_id'],pid=os.getpid(),
                            gpu_name=torch.cuda.get_device_name(0),cudnn=torch.backends.cudnn.enabled,
                            TF32_matmul=torch.backends.cuda.matmul.allow_tf32,TF32_cudnn=torch.backends.cudnn.allow_tf32,
                            deterministic=torch.are_deterministic_algorithms_enabled(),update=value,
                            model_digest=tensor_digest(trainer.model.state_dict()))
                        if first['model_digest']==_read(root/'INITIALIZATION.json')['model_digest']:
                            raise ValueError('First update did not change model')
                        if not (root/'FIRST_CUDA_UPDATE.json').exists(): _write(root/'FIRST_CUDA_UPDATE.json',first)
                        print('LIBMOON_FORMAL '+json.dumps(first,allow_nan=False),flush=True)
                    if on_update:on_update(value)
                while trainer.completed_epochs<config['epochs']:
                    fact=trainer.train_epoch(train,on_update=event)
                    epoch=trainer.completed_epochs
                    if pairing:
                        expected=pairing['epochs'][str(epoch)]
                        if any(fact[k]!=v for k,v in expected.items()): raise ValueError('Paired batch/augmentation mismatch')
                    validation=None;validation_outputs=None
                    if epoch==config['epochs']:
                        validation,logits=evaluate_cifar100(trainer.model,val,return_outputs=True)
                        values_path=root/'boundaries'/f'{epoch:03}-{attempt}.validation.npz'
                        np.savez_compressed(values_path,logits=logits,labels=val.labels,task_ids=val.task_ids,source_indices=val.source_indices)
                        validation_outputs=dict(path=str(values_path.relative_to(root)),sha256=file_digest(values_path))
                    elif epoch in config['validation_epochs']:validation=evaluate_cifar100(trainer.model,val)
                    slot=root/f'rolling-{epoch%2}.pt'
                    temporary=root/f'.epoch-{epoch}-{attempt}.pt'
                    trainer.save_checkpoint(temporary,context=context)
                    digest=file_digest(temporary)
                    saved=torch.load(temporary,map_location='cpu',weights_only=True)
                    if not _same(saved,trainer.state_dict(context)): raise ValueError('Written checkpoint state mismatch')
                    # The alternate slot cannot be CURRENT. Never replace an external path.
                    temporary.replace(slot)
                    if epoch in config['milestone_epochs']:_milestone(slot,root/'milestones'/f'epoch-{epoch:03}.pt')
                    boundary=root/'boundaries'/f'{epoch:03}-{attempt}.json'
                    record=dict(epoch=epoch,attempt=attempt,fact=fact,validation=validation,
                        validation_outputs=validation_outputs,
                        checkpoint=str(slot.relative_to(root)),checkpoint_sha256=digest,previous_boundary=current['boundary'],
                        model_digest=tensor_digest(trainer.model.state_dict()))
                    _write(boundary,record)
                    current=dict(epoch=epoch,checkpoint=record['checkpoint'],checkpoint_sha256=digest,boundary=str(boundary.relative_to(root)))
                    _write(root/'CURRENT.json',current,replace=True)
                    if config['formal_training']:
                        print('LIBMOON_FORMAL '+json.dumps(dict(event='EPOCH_COMMITTED',run_id=config['run_id'],
                            epoch=epoch,updates=trainer.global_updates,training_seconds=fact['training_seconds'],
                            paired_inputs_verified=pairing is not None),allow_nan=False),flush=True)
                    if on_epoch_committed:on_epoch_committed(record)
                log.flush();os.fsync(log.fileno())
            # Freeze final model once. Finalization is recoverable without training.
            final_boundary=_read(root/current['boundary'])
            bundle=root/'model_bundle'
            if not bundle.exists():
                temporary_bundle=root/f'.bundle-{attempt}'
                save_cifar100_bundle(trainer.model,temporary_bundle,data_metadata=train.metadata,
                    metadata=dict(method_identity=trainer.method,seed=config['seed'],context=context,run_id=config['run_id'],
                                  formal_training=config['formal_training'],final_epoch=config['epochs']))
                temporary_bundle.replace(bundle)
            predictor=CIFAR100Predictor.load(bundle,device='cpu')
            if tensor_digest(predictor.network.state_dict())!=final_boundary['model_digest']:
                raise ValueError('Final bundle/checkpoint identity mismatch')
            result=dict(status='physical_training_complete_pending_scientific_acceptance',run_id=config['run_id'],
                method=config['method'],seed=config['seed'],completed_epochs=trainer.completed_epochs,global_updates=trainer.global_updates,
                final_model_digest=final_boundary['model_digest'],bundle_weights_sha256=file_digest(bundle/'weights.pt'),
                bundle_metadata_sha256=file_digest(bundle/'metadata.json'),final_validation=final_boundary['validation'],
                final_validation_outputs=final_boundary['validation_outputs'],
                train_identity=train.identity,validation_identity=val.identity,run_spec_sha256=context['run_spec_sha256'],
                training_metadata_sha256=file_digest(Path(data_root)/'tasks.json') if datasets is None else None,
                work_accounting=work_accounting(root),
                formal_training=config['formal_training'],official_test_used=False,wall_time_limit=None)
            _write(root/'RESULT.json',result)
            _write(root/'attempts'/f'{attempt}.end.json',dict(status='completed',elapsed_seconds=time.perf_counter()-started,
                new_committed_updates=trainer.global_updates-completed_before,at=_now()))
            return result
        except BaseException as error:
            _write(root/'attempts'/f'{attempt}.failure.json',dict(error=str(error),traceback=traceback.format_exc(),at=_now(),
                observed_updates=trainer.global_updates,committed_boundary=_read(root/'CURRENT.json') if (root/'CURRENT.json').exists() else None,
                elapsed_seconds=time.perf_counter()-started,automatic_retry=False))
            raise


def verify_final_cpu_reload(root, data_root, *, dataset=None):
    """Run in a fresh CPU-only process, with the original cross-device gates."""
    if torch.version.cuda is not None: raise ValueError('Use the CPU-only validation runtime')
    _runtime('cpu');root=Path(root);result=_read(root/'RESULT.json')
    if file_digest(root/'model_bundle/weights.pt')!=result['bundle_weights_sha256'] or file_digest(root/'model_bundle/metadata.json')!=result['bundle_metadata_sha256']:
        raise ValueError('Final bundle identity mismatch')
    val=dataset if dataset is not None else CIFAR100Tasks(data_root,'val')
    if val.identity!=result['validation_identity']: raise ValueError('CPU validation data identity mismatch')
    predictor=CIFAR100Predictor.load(root/'model_bundle',device='cpu')
    if tensor_digest(predictor.network.state_dict())!=result['final_model_digest']: raise ValueError('CPU bundle state mismatch')
    artifact=result['final_validation_outputs'];path=root/artifact['path']
    if file_digest(path)!=artifact['sha256']: raise ValueError('Reference validation output hash mismatch')
    metrics,actual=evaluate_cifar100(predictor.network,val,return_outputs=True)
    with np.load(path,allow_pickle=False) as saved:
        if not np.array_equal(saved['labels'],val.labels) or not np.array_equal(saved['task_ids'],val.task_ids) or not np.array_equal(saved['source_indices'],val.source_indices):
            raise ValueError('Validation row identity mismatch')
        expected=saved['logits'].astype(np.float64)
    actual=actual.astype(np.float64)
    error=float(np.linalg.norm(actual-expected)/max(float(np.linalg.norm(expected)),1e-12))
    if error>2e-4: raise ValueError('CPU normalized logits difference exceeds 2e-4')
    reference=np.asarray(result['final_validation']['per_task_CE'])
    cpu_ce=np.asarray(metrics['per_task_CE']);limits=1e-5+2e-4*np.abs(cpu_ce)
    if np.any(np.abs(cpu_ce-reference)>limits): raise ValueError('CPU per-task CE difference exceeds original gate')
    receipt=dict(status='passed_fresh_CPU_reload',pid=os.getpid(),python=sys.executable,torch=str(torch.__version__),
        model_digest=result['final_model_digest'],validation_identity=val.identity,rows=len(val),
        logits_normalized_l2=error,logits_limit=2e-4,CE_atol=1e-5,CE_rtol=2e-4,
        per_task_CE_difference=np.abs(cpu_ce-reference).tolist(),per_task_CE_limit=limits.tolist(),
        checkpoint_bundle_tensors_exact=True,model_updates=0,official_test_used=False,at=_now())
    _write(root/'CPU_RELOAD.json',receipt);return receipt
