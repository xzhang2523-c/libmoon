"""One selected final trial: train, verify, then test and verify saved scores.

The outer final-grid runner must enforce the frozen source/runtime and data
identities. This primitive never selects a model or silently replaces evidence.
"""
import hashlib
import json
from pathlib import Path
import time

from scripts.benchmark_vlmop1 import write_json
from scripts.run_formal_evaluation import execution_lock
from scripts.tabular_checkpoint import dataset_identity
from scripts.tabular_final_training import audit_final_training, selected_job, train_final
from scripts.tabular_test_evaluation import audit_test, score_checkpoint


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inventory(folder, *, omit=()):
    return {p.relative_to(folder).as_posix(): sha(p) for p in Path(folder).rglob('*')
            if p.is_file() and p.relative_to(folder).as_posix() not in omit}


def execute_selected_trial(plan, job_id, output, *, train, validation, load_test,
                           expected_test_identity, protocol_digest, device='cuda'):
    """load_test is not invoked until a complete training trajectory is verified."""
    job, config = selected_job(plan, job_id)
    if config['device'] != device:
        raise ValueError('Training and audit device must match execution configuration')
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    with execution_lock(output):
        binding = dict(job_id=job_id, plan_digest=plan['preparation_digest'], protocol_digest=protocol_digest,
                       device=device, data_identity={'train':dataset_identity(train), 'val':dataset_identity(validation)},
                       test_identity=expected_test_identity)
        started_path = output/'started.json'
        if started_path.exists():
            if read(started_path) != binding:
                raise ValueError('Existing final trial identity differs')
        else:
            if {p.name for p in output.iterdir()} != {'execution.lock'}:
                raise ValueError('Unidentified existing final evidence')
            write_json(started_path, binding)
        result_path = output/'result.json'
        if result_path.exists():
            result = read(result_path)
            if any(result.get(k) != v for k,v in binding.items()):
                raise ValueError('Final result identity mismatch')
            if inventory(output, omit=('execution.lock','result.json')) != result['artifacts']:
                raise ValueError('Completed final evidence changed')
            trained = read(output/'training/result.json')
            for key in ['status','completed_epochs','model_count','completed_optimizer_updates','completed_training_examples']:
                if result[key] != trained[key]:
                    raise ValueError('Final summary differs from training evidence')
            scores = read(output/'test/test-metrics.json') if trained['status']=='completed' else None
            replay = read(output/'cpu-test-replay.json') if scores is not None else None
            if result['test_metrics'] != scores or result['cpu_prediction_replay'] != replay or result['test_predictions_executed'] != (scores is not None) or result['requested_epochs'] != job['epochs']:
                raise ValueError('Final summary differs from scoring evidence')
            return result
        stages = read(output/'stages.json') if (output/'stages.json').exists() else []
        def stage(name, status):
            stages.append(dict(stage=name,status=status,time_unix=time.time()))
            write_json(output/'stages.json',stages)
        training = output/'training'
        stage('training','entered')
        if training.exists() and not (training/'result.json').exists():
            raise RuntimeError('Interrupted final training: preserve and explicitly recover external interruption')
        if not training.exists():
            train_final(plan,job_id,training,train=train,validation=validation,protocol_digest=protocol_digest)
        trained = read(training/'result.json')
        actual = inventory(training, omit=('result.json',))
        if actual != trained['artifacts']:
            raise ValueError('Training evidence changed')
        stage('training_audit','entered')
        audit_path = output/'training-audit.json'
        audit_binding = dict(binding,training_result_sha256=sha(training/'result.json'))
        if audit_path.exists():
            receipt = read(audit_path)
            if receipt['binding'] != audit_binding:
                raise ValueError('Existing training audit differs; investigate instead of overwriting')
            audited = receipt['audit']
        else:
            audited = audit_final_training(plan,job_id,training,train=train,validation=validation,
                                           protocol_digest=protocol_digest,device=device)
            write_json(audit_path,dict(binding=audit_binding,audit=audited))
        if trained['status']=='completed' and not audited['full_trajectory_verified']:
            raise ValueError('Test access requires full trajectory verification')
        scores = None; cpu_replay = None
        if trained['status']=='completed':
            # The test loader is deliberately below the training/audit completion gate.
            stage('test_scoring','entered')
            test = load_test()
            prefs = [[p,1-p] for p in config['preference_first_coordinates']]
            expected_training = dict(seed=job['seed'],epoch_completed=job['epochs'],batch_size=config['batch_size'],
                                     scheme=job['scheme'],preferences=prefs,learning_rate=job['learning_rate'])
            kwargs = dict(test=test,expected_test_identity=expected_test_identity,expected_protocol_digest=protocol_digest,
                          expected_data_identity=binding['data_identity'],expected_training=expected_training,
                          evaluation_seeds=config['evaluation_seeds'])
            checkpoint = training/f'epoch-{job["epochs"]:03d}'/'checkpoint'
            score_folder = output/'test'
            if score_folder.exists() and not (score_folder/'COMPLETE.json').exists():
                raise RuntimeError('Interrupted test scoring: preserve and explicitly recover external interruption')
            if not score_folder.exists():
                score_checkpoint(checkpoint,score_folder,device=device,**kwargs)
            checked = audit_test(score_folder,checkpoint,device=device,**kwargs)
            write_json(output/'test-audit.json',checked)
            cpu_replay = audit_test(score_folder,checkpoint,device='cpu',portable=True,**kwargs)
            write_json(output/'cpu-test-replay.json',cpu_replay)
            scores = read(score_folder/'test-metrics.json')
        elif trained['status'] not in {'algorithm_error','nonfinite'}:
            raise ValueError('Unknown final training status')
        stage('trial','completed' if scores is not None else 'training_failed')
        result = dict(binding,status=trained['status'],requested_epochs=job['epochs'],
                      completed_epochs=trained['completed_epochs'],model_count=job['model_count'],
                      completed_optimizer_updates=trained['completed_optimizer_updates'],
                      completed_training_examples=trained['completed_training_examples'],
                      test_metrics=scores,cpu_prediction_replay=cpu_replay,
                      test_predictions_executed=scores is not None,
                      artifacts=inventory(output,omit=('execution.lock','result.json')))
        write_json(result_path,result)
        return result
