"""Epoch-transaction runner and fixed-final-model test consumption.

Training never loads official test. Interrupted attempts retain their update
logs; CURRENT commits complete epochs, with two alternating recovery slots.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np
import torch

from libmoon.model.cifar100_training import CIFAR100Trainer, tensor_digest, canonical_method
from libmoon.model.cifar100_predictor import evaluate_cifar100, save_cifar100_bundle, CIFAR100Predictor
from libmoon.problem.mtl.loaders.cifar100_loader import CIFAR100Tasks, file_digest
from libmoon.problem.mtl.loaders.cifar100_test import CIFAR100OfficialTest, prepare_cifar100_test


def _now(): return datetime.now(timezone.utc).isoformat()
def _read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def _digest(value): return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _write(path, value, *, replace=False):
    path = Path(path)
    if path.exists() and not replace: raise FileExistsError(path)
    temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    temporary.replace(path)


@contextmanager
def _lock(root):
    # OS-held byte lock releases even on abrupt process exit; evidence remains.
    with (root/'runner.lock').open('a+b') as stream:
        stream.seek(0);stream.write(b'0');stream.flush();stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try: yield
        finally:
            stream.seek(0)
            if os.name == 'nt': msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else: fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _same(a, b):
    if isinstance(a, torch.Tensor): return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict): return a.keys() == b.keys() and all(_same(v,b[k]) for k,v in a.items())
    if isinstance(a, (list,tuple)): return type(a) is type(b) and len(a) == len(b) and all(_same(x,y) for x,y in zip(a,b))
    return a == b


def _milestone(source, target):
    if target.exists():
        if not _same(torch.load(source, map_location='cpu', weights_only=True), torch.load(target, map_location='cpu', weights_only=True)):
            raise ValueError('Existing milestone disagrees with restored execution')
        return
    with source.open('rb') as src, target.open('xb') as dst:
        shutil.copyfileobj(src,dst);dst.flush();os.fsync(dst.fileno())
    if file_digest(source) != file_digest(target): raise IOError('Milestone copy hash mismatch')


def validate_run_config(config):
    required = {'run_id','method','seed','epochs','per_task_batch','milestone_epochs','validation_epochs',
                'execution_identity','formal_training'}
    if not required.issubset(config): raise ValueError('Missing run configuration fields')
    if not isinstance(config['run_id'], str) or not config['run_id'] or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in config['run_id']):
        raise ValueError('Invalid run ID')
    canonical_method(config['method'])
    for key in ('seed','epochs','per_task_batch'):
        if isinstance(config[key],bool) or not isinstance(config[key],int) or config[key] < (0 if key=='seed' else 1):
            raise ValueError('Invalid run counters')
    for key in ('milestone_epochs','validation_epochs'):
        values=config[key]
        if not isinstance(values,list) or any(type(x) is not int or not 1 <= x <= config['epochs'] for x in values) or values != sorted(set(values)):
            raise ValueError('Invalid epoch schedule')
    if config['epochs'] not in config['milestone_epochs'] or config['epochs'] not in config['validation_epochs']:
        raise ValueError('Final epoch must be retained and evaluated')
    if type(config['formal_training']) is not bool or not config['execution_identity']:
        raise ValueError('Missing execution identity')
    if config['formal_training']:
        if not config.get('formal_training_authorized',False): raise ValueError('Formal execution is not authorized')
        if config['method'] not in ('ls','mgda','pcgrad','famo') or config['seed'] not in (10,11,12) or config['epochs'] != 100 or config['per_task_batch'] != 10:
            raise ValueError('Formal run differs from the four-method candidate')
        if config['milestone_epochs'] != [25,50,75,100] or config['validation_epochs'] != [25,50,75,100]:
            raise ValueError('Formal epoch schedule mismatch')
    return json.loads(json.dumps(config,allow_nan=False))


def _runtime(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.enabled=False;torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if torch.device(device).type=='cuda' and os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise ValueError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA startup')


def work_accounting(root):
    """Count durable update events separately from committed training budget."""
    root=Path(root);current=_read(root/'CURRENT.json');boundary=current['boundary']
    valid=[]
    while boundary:
        row=_read(root/boundary);valid.append(row);boundary=row['previous_boundary']
    observed=visits=0;incomplete_log_lines=0
    for path in (root/'attempts').glob('*.updates.jsonl'):
        for line in path.read_text(encoding='utf-8').splitlines():
            try: row=json.loads(line)
            except json.JSONDecodeError: incomplete_log_lines+=1;continue
            observed+=1;visits+=row['sample_count']
    committed_updates=sum(r['fact']['new_updates'] for r in valid)
    committed_visits=sum(r['fact']['sample_count'] for r in valid)
    return dict(committed_model_updates=committed_updates,committed_training_visits=committed_visits,
        durably_observed_model_updates=observed,durably_observed_training_visits=visits,
        extra_observed_updates=observed-committed_updates,extra_observed_training_visits=visits-committed_visits,
        incomplete_log_lines=incomplete_log_lines,
        boundary='An abrupt crash can lose the final buffered update record; observed extra work is a lower bound.')


def run_cifar100(config, data_root, output, *, device='cpu', resume=False,
                 trainer_factory=None, datasets=None, on_update=None, on_epoch_committed=None):
    """Run to the configured final epoch, with explicit manual resume only.

    Injection hooks/datasets are for engineering fixtures and rejected in formal
    mode. No test dataset is loaded and no subprocess/deadline is introduced.
    """
    config=validate_run_config(config);root=Path(output)
    if config['formal_training'] and (trainer_factory is not None or datasets is not None or on_update is not None or on_epoch_committed is not None):
        raise ValueError('Formal execution requires canonical data, model and logging')
    _runtime(device)
    train,val = datasets if datasets is not None else (CIFAR100Tasks(data_root,'train'),CIFAR100Tasks(data_root,'val'))
    if train.split!='train' or val.split!='val': raise ValueError('Runner uses train and validation only')
    if config['formal_training'] and (len(train)!=45000 or len(val)!=5000 or train.metadata['split_seed']!=20261019):
        raise ValueError('Formal data split mismatch')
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
        if trainer.method!=canonical_method(config['method']) or trainer.seed!=config['seed'] or trainer.per_task_batch!=config['per_task_batch']:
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
                trainer.save_checkpoint(root/'initial-state.pt',context=context)
                torch.save(trainer.state_dict(context)['model_state'],root/'initial_weights.pt')
                _write(root/'INITIALIZATION.json',dict(model_digest=tensor_digest(trainer.model.state_dict()),config=trainer.config(),context=context))
                current=dict(epoch=0,checkpoint='initial-state.pt',checkpoint_sha256=file_digest(root/'initial-state.pt'),boundary=None)
                _write(root/'CURRENT.json',current)
            with updates_path.open('x',encoding='utf-8') as log:
                def event(value):
                    log.write(json.dumps(dict(value,attempt=attempt,observed_at=_now()),allow_nan=False)+'\n');log.flush()
                    if value['global_update']%10==0: os.fsync(log.fileno())
                    if on_update:on_update(value)
                while trainer.completed_epochs<config['epochs']:
                    fact=trainer.train_epoch(train,on_update=event)
                    epoch=trainer.completed_epochs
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


def fixed_final_roster(run_roots, output, *, expected_runs):
    """Fix every final artifact identity before any official test access."""
    if len(run_roots)!=len(expected_runs): raise ValueError('Incomplete final model roster')
    rows=[]
    for path in run_roots:
        root=Path(path);result=_read(root/'RESULT.json');spec=_read(root/'RUN.json')
        expected=next((r for r in expected_runs if r['id']==result['run_id']),None)
        if expected is None or result['method']!=expected['method'] or result['seed']!=expected['seed'] or result['completed_epochs']!=expected['epochs']:
            raise ValueError('Final model roster mismatch')
        if result['formal_training']:
            receipt=_read(root/'CPU_RELOAD.json')
            if receipt['status']!='passed_fresh_CPU_reload' or receipt['model_digest']!=result['final_model_digest']:
                raise ValueError('Formal final model needs its CPU reload receipt')
        bundle=root/'model_bundle'
        if file_digest(bundle/'weights.pt')!=result['bundle_weights_sha256'] or file_digest(bundle/'metadata.json')!=result['bundle_metadata_sha256']:
            raise ValueError('Final bundle hash mismatch')
        current=_read(root/'CURRENT.json')
        if file_digest(root/current['checkpoint'])!=current['checkpoint_sha256']: raise ValueError('Final checkpoint hash mismatch')
        rows.append(dict(run_id=result['run_id'],method=result['method'],seed=result['seed'],epochs=result['completed_epochs'],
            bundle=str(bundle.resolve()),weights_sha256=result['bundle_weights_sha256'],metadata_sha256=result['bundle_metadata_sha256'],
            model_digest=result['final_model_digest'],run_spec_sha256=_digest(spec),formal_training=result['formal_training'],
            training_metadata_sha256=result['training_metadata_sha256']))
    if len({r['run_id'] for r in rows})!=len(rows): raise ValueError('Duplicate final model')
    roster=dict(schema='libmoon.cifar100.final_roster.v1',models=sorted(rows,key=lambda r:r['run_id']),created_at=_now())
    _write(Path(output),roster)
    return roster


def evaluate_final_roster(roster_path, test_root, output, *, training_metadata_sha256,
                          dataset=None, batch_size=200, resume=False):
    """One CPU test evaluation per fixed model; partial attempts are preserved.

    Fixture datasets require an all-engineering roster. Formal test artifacts
    require every core method/seed at epoch100. Evaluation never selects models.
    """
    roster=_read(roster_path);models=roster['models']
    formal=any(r['formal_training'] for r in models)
    if dataset is None and not formal: raise ValueError('Official test requires the formal final roster')
    if formal:
        if dataset is not None or not all(r['formal_training'] for r in models): raise ValueError('Formal evaluation cannot use fixture data')
        expected={(m,s) for m in ('ls','mgda','pcgrad','famo') for s in (10,11,12)}
        if {(r['method'],r['seed']) for r in models}!=expected or len(models)!=12 or any(r['epochs']!=100 for r in models):
            raise ValueError('Official test requires all twelve fixed final models')
        if any(r['training_metadata_sha256']!=training_metadata_sha256 for r in models):
            raise ValueError('Final models and test training metadata differ')
    for row in models:
        bundle=Path(row['bundle'])
        if file_digest(bundle/'weights.pt')!=row['weights_sha256'] or file_digest(bundle/'metadata.json')!=row['metadata_sha256']:
            raise ValueError('Roster bundle changed')
    root=Path(output);roster_sha=file_digest(roster_path)
    consumption=Path(roster_path).with_suffix('.test-consumption.json')
    identity=dict(roster_sha256=roster_sha,output=str(root.resolve()))
    if consumption.exists():
        if not resume or _read(consumption)!=identity: raise ValueError('This fixed roster already has a test consumption directory; explicitly resume it')
    else:_write(consumption,identity)
    root.mkdir(parents=True,exist_ok=resume)
    if not (root/'CONSUMPTION_STARTED.json').exists():
        _write(root/'CONSUMPTION_STARTED.json',dict(roster_sha256=roster_sha,at=_now(),formal_training=formal))
    elif _read(root/'CONSUMPTION_STARTED.json')['roster_sha256']!=roster_sha:
        raise ValueError('Test consumption roster mismatch')
    test=dataset if dataset is not None else CIFAR100OfficialTest(test_root,expected_training_metadata_sha256=training_metadata_sha256)
    results=[]
    for row in models:
        result_path=root/f"{row['run_id']}.json"
        if result_path.exists():
            saved=_read(result_path)
            if any(saved[k]!=v for k,v in row.items()) or saved['test_identity']!=test.identity or file_digest(root/f"{row['run_id']}.outputs.npz")!=saved['output_sha256']:
                raise ValueError('Completed test evaluation identity mismatch')
            results.append(saved);continue
        predictor=CIFAR100Predictor.load(row['bundle'],device='cpu')
        if any(predictor.metadata[k]!=test.metadata[k] for k in ('mean','std','task_classes')):
            raise ValueError('Test preprocessing/task mapping differs from final model')
        metrics,logits=evaluate_cifar100(predictor.network,test,batch_size=batch_size,return_outputs=True)
        if tensor_digest(predictor.network.state_dict())!=row['model_digest']: raise ValueError('Final model changed during evaluation')
        np.savez_compressed(root/f"{row['run_id']}.outputs.npz",logits=logits,labels=test.labels,task_ids=test.task_ids,source_indices=test.source_indices)
        result=dict(row,metrics=metrics,test_identity=test.identity,output_sha256=file_digest(root/f"{row['run_id']}.outputs.npz"))
        _write(result_path,result);results.append(result)
    grouped={}
    for method in sorted({r['method'] for r in results}):
        values=[r['metrics']['macro_accuracy'] for r in results if r['method']==method]
        grouped[method]=dict(seeds=len(values),mean=float(np.mean(values)),sample_SD=float(np.std(values,ddof=1)) if len(values)>1 else None)
    paired=[]
    for seed in sorted({r['seed'] for r in results}):
        scores={r['method']:r['metrics']['macro_accuracy'] for r in results if r['seed']==seed}
        if 'ls' in scores:paired.append(dict(seed=seed,accuracy_difference_from_LS={m:v-scores['ls'] for m,v in scores.items()}))
    summary=dict(status='final_test_evaluated_pending_scientific_acceptance',roster_sha256=file_digest(roster_path),
        test_identity=test.identity,results=results,method_statistics=grouped,paired_seed_differences=paired,
        official_test_used=dataset is None,formal_training=formal,independent_unit='model_run',at=_now())
    _write(root/'SUMMARY.json',summary,replace=(root/'SUMMARY.json').exists());return summary


def execute_cifar100_queue(plan_path, output, *, device='cuda:0', resume=False):
    """Explicit entry for a separately authorized, bound twelve-run plan.

    Merely loading a candidate cannot dispatch work. There is no automatic
    resume/retry or official test consumption at queue completion.
    """
    plan=_read(plan_path)
    if not plan.get('can_dispatch') or not plan.get('formal_training_authorized'):
        raise ValueError('Candidate plan is not enabled for formal dispatch')
    runs=plan['runs']
    expected={(m,s) for m in ('ls','mgda','pcgrad','famo') for s in (10,11,12)}
    if len(runs)!=12 or {(r['method'],r['seed']) for r in runs}!=expected or len({r['id'] for r in runs})!=12:
        raise ValueError('Formal queue must contain the fixed twelve distinct runs')
    for item in plan['binding_files']:
        if file_digest(item['path'])!=item['sha256']: raise ValueError('Execution binding mismatch: '+item['path'])
    if str(torch.__version__)!=plan['torch_version'] or torch.device(device).type!='cuda':
        raise ValueError('Formal runtime mismatch')
    root=Path(output);root.mkdir(parents=True,exist_ok=resume)
    identity=file_digest(plan_path)
    if resume:
        if _read(root/'QUEUE.json')['plan_sha256']!=identity: raise ValueError('Queue plan changed')
    else:_write(root/'QUEUE.json',dict(plan_sha256=identity,started_at=_now(),wall_time_limit=None,automatic_retry=False))
    roots=[]
    for row in runs:
        config=dict(run_id=row['id'],method=row['method'],seed=row['seed'],epochs=100,per_task_batch=10,
            milestone_epochs=[25,50,75,100],validation_epochs=[25,50,75,100],execution_identity=identity,
            formal_training=True,formal_training_authorized=True)
        path=root/row['id']
        run_cifar100(config,plan['data_root'],path,device=device,resume=resume and path.exists())
        if not (path/'CPU_RELOAD.json').exists():
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                     OPENBLAS_NUM_THREADS='1',PYTHONPATH=plan['package_root'],PYTHONNOUSERSITE='1')
            with (path/f'cpu-reload-{uuid.uuid4().hex}.log').open('x',encoding='utf-8') as log:
                child=subprocess.run([plan['CPU_python'],'-X','utf8','-B','-m','libmoon.model.cifar100_runner',
                    str(path),plan['data_root']],env=env,cwd=plan['package_root'],stdout=log,stderr=subprocess.STDOUT)
            if child.returncode: raise RuntimeError('Final CPU reload failed; no retry')
        roots.append(path)
    roster_path=root/'FINAL_MODEL_ROSTER.json'
    if not roster_path.exists():fixed_final_roster(roots,roster_path,expected_runs=runs)
    _write(root/'TRAINING_COMPLETE.json',dict(status='physical_training_complete_pending_scientific_acceptance',
        final_roster_sha256=file_digest(roster_path),official_test_used=False,at=_now()),replace=(root/'TRAINING_COMPLETE.json').exists())
    return roster_path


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


if __name__=='__main__':
    verify_final_cpu_reload(sys.argv[1],sys.argv[2])
