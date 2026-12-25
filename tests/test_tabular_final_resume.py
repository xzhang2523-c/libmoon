import copy
import json
from pathlib import Path
import runpy

import numpy as np
import pytest
import torch

from scripts import tabular_final_training as original
from scripts.tabular_final_resume import resume_final
from scripts.tabular_resume_state import inventory
from scripts.audit_tabular_trajectory import exact_state
from scripts.prepare_tabular_evaluation import build_plan
from scripts.prepare_formal_evaluation import digest

fixture=runpy.run_path(str(Path(__file__).with_name('test_tabular_final_training.py')))['fixture']


class ExternalStop(BaseException):pass


def interrupt(monkeypatch,after):
    train=original.train_epoch;steps=0
    def wrapped(*args,**kwargs):
        record=kwargs['on_batch']
        def batch(item):
            nonlocal steps
            record(item);steps+=1
            if steps==after:raise ExternalStop('injected external interruption')
        kwargs['on_batch']=batch;return train(*args,**kwargs)
    monkeypatch.setattr(original,'train_epoch',wrapped)


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('scheme',['preference_conditioned','independent_fixed_preference_bank'])
def test_final_resume_exact_trajectory_and_audit(tmp_path,monkeypatch,device,scheme):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    plan,_,train,val=fixture(scheme);plan['config']['device']=device
    plan=build_plan({'config':plan['config']},plan['selections']);plan['preparation_digest']=digest(plan)
    job=plan['jobs'][0];kw=dict(train=train,validation=val,protocol_digest='fixture-resume')
    baseline=tmp_path/'baseline';partial=tmp_path/'partial';target=tmp_path/'resumed'
    original.train_final(plan,job['job_id'],baseline,**kw)
    with monkeypatch.context() as patch:
        interrupt(patch,job['model_count']*2+1)
        with pytest.raises(ExternalStop):original.train_final(plan,job['job_id'],partial,**kw)
    before=inventory(partial)
    result=resume_final(plan,job['job_id'],target,source=partial,reason='fixture external stop',**kw)
    assert inventory(partial)==before and result['elapsed_with_io'] is None
    assert result['completed_optimizer_updates']==job['model_count']*4
    for index in range(job['model_count']):
        name=f'epoch-002/checkpoint/model-{index:02d}.pt'
        exact_state(torch.load(target/name,weights_only=True),torch.load(baseline/name,weights_only=True))
        with np.load(target/f'epoch-002/train-{index:02d}.npz') as a,np.load(baseline/f'epoch-002/train-{index:02d}.npz') as b:
            for key in a.files:assert np.array_equal(a[key],b[key])
    assert original.audit_final_training(plan,job['job_id'],target,device=device,**kw)['full_trajectory_verified']
    with pytest.raises(ValueError,match='Terminal'):
        resume_final(plan,job['job_id'],tmp_path/'bad',source=target,reason='retry',**kw)


def test_final_recovery_entrypoint_preserves_test_gate(tmp_path, monkeypatch, retained_evidence_space):
    from scripts import tabular_final_watchdog as entry
    from scripts import run_tabular_evaluation as base
    from scripts import recover_tabular_evaluation as recovery
    from scripts import tabular_final_pipeline as pipeline
    from scripts.tabular_checkpoint import dataset_identity
    plan,_,train,val=fixture('preference_conditioned')
    plan['config']['evaluation_seeds']=[100]
    plan=build_plan({'config':plan['config']},plan['selections']);plan['preparation_digest']=digest(plan)
    job=plan['jobs'][0];test=copy.copy(val);test.split='test';test.row_indices=np.arange(8)+200
    protocol=dict(plan=plan,storage_estimate_bytes=0,
        data_preflight={'datasets':{'credit':{'splits':{'test':{'identity':dataset_identity(test)}}}}})
    output=tmp_path/'grid';folder=output/'runs'/job['job_id']
    with monkeypatch.context() as patch:
        interrupt(patch,3)
        with pytest.raises(ExternalStop):
            pipeline.execute_selected_trial(plan,job['job_id'],folder,train=train,validation=val,
                load_test=lambda:pytest.fail('premature test access'),expected_test_identity=dataset_identity(test),
                protocol_digest=digest(protocol),device='cpu')
    original_lock=base.execution_lock; shared=tmp_path/'shared';shared.mkdir()
    monkeypatch.setattr(base,'execution_lock',lambda p:original_lock(output if Path(p)==output else shared))
    monkeypatch.setattr(base,'validate',lambda p:protocol);monkeypatch.setattr(recovery,'validate',lambda p:protocol)
    monkeypatch.setattr(base,'configure_cuda',lambda:None)
    monkeypatch.setattr(base,'check_execution_gpu',lambda *a:None)
    monkeypatch.setattr(base,'load_data',lambda *a:(train,val))
    def load_test(*args):
        assert json.loads((folder/'training-audit.json').read_text())['audit']['full_trajectory_verified']
        return test
    monkeypatch.setattr(base,'test_loader',load_test)
    retained_evidence_space(output)
    entry.execute(output,'injected external interruption')
    assert json.loads((folder/'training/resume.json').read_text())['resumed_after_epoch']==1
    assert json.loads((folder/'result.json').read_text())['test_predictions_executed']
    assert json.loads((output/'ACTIVE_RUN.json').read_text())['status']=='completed'


def test_initial_final_worker_error_is_not_automatically_retried(tmp_path,monkeypatch):
    import os
    from scripts import tabular_final_watchdog as entry
    from scripts.tabular_watchdog import decision
    output=tmp_path/'grid';(output/'runs').mkdir(parents=True)
    session=output/'sessions/initial'
    # This tests failure policy, not the Windows process API. Native process
    # identity/handle behavior is covered by test_tabular_watchdog on Windows.
    worker_identity=dict(pid=os.getpid(),creation=116444736000000000)
    monkeypatch.setattr(entry,'identity',lambda pid:dict(worker_identity,pid=pid))
    monkeypatch.setattr(entry,'start_awake',lambda *a:None)
    def fail(*args):raise ValueError('Frozen-source identity mismatch')
    monkeypatch.setattr(entry,'execute',fail)
    with pytest.raises(ValueError,match='Frozen-source'):
        entry.worker(output,session,'fixture initial launch')
    assert json.loads((session/'worker.json').read_text())==worker_identity
    assert 'Frozen-source' in json.loads((output/'STOPPED.json').read_text())['error']
    assert decision(output,worker_identity,attempt=None)=='recorded_failure'
