"""Resume must preserve the actual trajectory, not merely final quality metrics."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import scripts.tabular_trial as original
import scripts.tabular_trial_resume as resumed
from scripts.audit_tabular_trajectory import exact_state
from scripts.audit_tabular_trial import audit_trial
from scripts.tabular_resume_state import inventory


class PowerLoss(BaseException):
    """An external stop bypasses the recorded algorithm-failure path."""


def fixture(device, scheme):
    config = json.loads((Path(__file__).resolve().parents[1]/'docs/evaluation_protocol.json').read_text())['tabular']
    config.update(device=device, batch_size=4, max_development_epochs=3)
    train = SimpleNamespace(split='train', x=torch.arange(24,dtype=torch.float32).reshape(8,3)/24,
        y=torch.tensor([0,1]*4), s=torch.tensor([0,0,1,1]*2),
        row_indices=np.arange(8), feature_names=['a','b','c'])
    val = copy.copy(train); val.split='val'; val.row_indices=np.arange(8)+100; val.x=train.x+.07
    identity = dict(dataset='credit', scheme=scheme, seed=73, learning_rate=.001,
                    phase='calibration', protocol_digest='resume-fixture-only')
    kwargs = dict(dataset_name='credit', **{k:v for k,v in identity.items() if k!='dataset'}, config=config)
    return train, val, identity, kwargs


def interrupt(module, monkeypatch, after):
    original_epoch = module.train_epoch
    steps = 0
    def epoch(*args, **kwargs):
        recorder = kwargs['on_batch']
        def batch(item):
            nonlocal steps
            recorder(item); steps += 1
            if steps == after:
                raise PowerLoss('external interruption after an optimizer update')
        kwargs['on_batch'] = batch
        return original_epoch(*args, **kwargs)
    monkeypatch.setattr(module, 'train_epoch', epoch)


@pytest.mark.parametrize('device', ['cpu','cuda'])
@pytest.mark.parametrize('scheme', ['preference_conditioned','independent_fixed_preference_bank'])
def test_mid_epoch_resume_matches_uninterrupted_and_full_audit(tmp_path, monkeypatch, device, scheme):
    if device=='cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    train,val,identity,kwargs = fixture(device,scheme)
    baseline = tmp_path/'baseline'; partial=tmp_path/'interrupted'; target=tmp_path/'resumed'
    expected = original.run_trial(train,val,folder=baseline,**kwargs)
    count = 1 if scheme=='preference_conditioned' else 11
    with monkeypatch.context() as patch:
        # At least one complete epoch; bank interrupt occurs mid-model later in the bank.
        interrupt(original, patch, 2*count+(1 if count==1 else 9))
        with pytest.raises(PowerLoss):
            original.run_trial(train,val,folder=partial,**kwargs)
    source_hashes = inventory(partial)
    actual = resumed.resume_trial(train,val,folder=target,source=partial,reason='injected power loss',**kwargs)
    assert inventory(partial)==source_hashes
    assert json.loads((target/'resume.json').read_text())['resumed_after_epoch']==1
    for key in ('status','completed_epochs','model_count','completed_optimizer_updates',
                'completed_training_examples','validation_forward_examples','validation_records'):
        assert actual[key]==expected[key]
    assert actual['elapsed_with_validation_and_io'] is None
    for epoch in range(1,4):
        left=baseline/f'epoch-{epoch:03d}'; right=target/f'epoch-{epoch:03d}'
        for name in [f'train-{i:02d}.npz' for i in range(count)]+['validation.npz']:
            with np.load(left/name) as a, np.load(right/name) as b:
                assert set(a.files)==set(b.files)
                for field in a.files:
                    assert np.array_equal(a[field],b[field]), (epoch,name,field)
        for index in range(count):
            name=f'checkpoint/model-{index:02d}.pt'
            exact_state(torch.load(right/name,weights_only=True),torch.load(left/name,weights_only=True))
    audit = audit_trial(target,train=train,validation=val,expected_identity=identity,
                        expected_config=kwargs['config'],device=device,replay_completed_training=True)
    assert audit['objective_and_optimizer_trajectory_verified']
    # Same terminal outputs may not be resumed again to obtain a better result.
    with pytest.raises(ValueError,match='Terminal'):
        resumed.resume_trial(train,val,folder=tmp_path/'illegal',source=target,reason='retry',**kwargs)


@pytest.mark.parametrize('damage', ['weights','commit','data','config','missing_epoch'])
def test_resume_fails_closed_without_mutating_source(tmp_path, monkeypatch, damage):
    train,val,_,kwargs=fixture('cpu','preference_conditioned'); source=tmp_path/'source'
    with monkeypatch.context() as patch:
        interrupt(original,patch,5)
        with pytest.raises(PowerLoss):
            original.run_trial(train,val,folder=source,**kwargs)
    if damage=='weights':
        p=source/'epoch-002/checkpoint/model-00.pt'; p.write_bytes(p.read_bytes()+b'broken')
    elif damage=='commit':
        (source/'epoch-002/checkpoint/COMPLETE.json').write_text('{}')
    elif damage=='data':
        train.x=train.x+1
    elif damage=='config':
        kwargs['config']['batch_size']=8
    else:
        (source/'epoch-001').rename(source/'epoch-009')
    before=inventory(source)
    with pytest.raises((ValueError,KeyError)):
        resumed.resume_trial(train,val,folder=tmp_path/'target',source=source,reason='external stop',**kwargs)
    assert inventory(source)==before
    assert not (tmp_path/'target').exists()


def test_repeated_interruption_uses_latest_complete_epoch(tmp_path,monkeypatch):
    train,val,identity,kwargs=fixture('cpu','preference_conditioned')
    source=tmp_path/'a'; second=tmp_path/'b'; final=tmp_path/'c'
    with monkeypatch.context() as patch:
        interrupt(original,patch,3)
        with pytest.raises(PowerLoss):
            original.run_trial(train,val,folder=source,**kwargs)
    with monkeypatch.context() as patch:
        interrupt(resumed,patch,3)
        with pytest.raises(PowerLoss):
            resumed.resume_trial(train,val,folder=second,source=source,reason='first stop',**kwargs)
    resumed.resume_trial(train,val,folder=final,source=second,reason='second stop',**kwargs)
    assert json.loads((final/'resume.json').read_text())['resumed_after_epoch']==2
    assert audit_trial(final,train=train,validation=val,expected_identity=identity,
                       expected_config=kwargs['config'],replay_completed_training=True)['objective_and_optimizer_trajectory_verified']


@pytest.mark.parametrize('boundary',['first_batch','checkpoint_before_record','all_epochs_before_result'])
def test_other_external_stop_boundaries(tmp_path,monkeypatch,boundary):
    train,val,identity,kwargs=fixture('cpu','preference_conditioned')
    source=tmp_path/'source'; target=tmp_path/'target'
    with monkeypatch.context() as patch:
        if boundary=='first_batch':
            interrupt(original,patch,1)
        else:
            write=original.write_json
            def stop(path,value):
                path=Path(path)
                if (boundary=='checkpoint_before_record' and path.name=='record.json') or (
                    boundary=='all_epochs_before_result' and path.name=='result.json'):
                    raise PowerLoss('interrupted write boundary')
                return write(path,value)
            patch.setattr(original,'write_json',stop)
        with pytest.raises(PowerLoss):
            original.run_trial(train,val,folder=source,**kwargs)
    result=resumed.resume_trial(train,val,folder=target,source=source,reason=boundary,**kwargs)
    assert result['completed_epochs']==3
    assert json.loads((target/'resume.json').read_text())['resumed_after_epoch']==(3 if boundary=='all_epochs_before_result' else 0)
    assert audit_trial(target,train=train,validation=val,expected_identity=identity,
                       expected_config=kwargs['config'],replay_completed_training=True)['objective_and_optimizer_trajectory_verified']


def test_recovery_entrypoint_archives_resumes_audits_and_selects(
    tmp_path, monkeypatch, retained_evidence_space
):
    import sys
    from scripts import run_tabular_development_resumable as entry
    from scripts.prepare_formal_evaluation import digest
    train,val,identity,kwargs=fixture('cpu','preference_conditioned')
    config=kwargs['config']
    config.update(datasets=[{'id':'credit'}],schemes=['preference_conditioned'],
                  learning_rates=[.001],development_seeds=[73])
    identity['phase']='development'; kwargs['phase']='development'
    job={k:v for k,v in identity.items() if k!='protocol_digest'}; job['job_id']='fixture-job'
    protocol=dict(config=config,jobs=[job],estimated_storage_bytes=0)
    identity['protocol_digest']=digest(protocol); kwargs['protocol_digest']=digest(protocol)
    output=tmp_path/'grid'; source=output/'runs'/'fixture-job'
    with monkeypatch.context() as patch:
        interrupt(original,patch,3)
        with pytest.raises(PowerLoss):
            original.run_trial(train,val,folder=source,**kwargs)
    before=inventory(source)
    # Use actual locks, recovery, trial, full auditor and selector. Only the
    # frozen production plan/data/device/exclusivity are replaced by this fixture.
    lock=entry.base.execution_lock
    synthetic_lock=tmp_path/'synthetic'; synthetic_lock.mkdir()
    monkeypatch.setattr(entry.base,'execution_lock',lambda p:lock(output if Path(p)==output else synthetic_lock))
    monkeypatch.setattr(entry.base,'validate',lambda p:protocol)
    monkeypatch.setattr(entry.base,'configure_cuda',lambda:None)
    monkeypatch.setattr(entry.base,'load_data',lambda p,d:(train,val))
    monkeypatch.setattr(entry,'observe_shared_gpu',lambda p:None)
    auditor=entry.base.audit_trial
    def cpu_audit(*a,**kw):
        kw['device']='cpu'; return auditor(*a,**kw)
    monkeypatch.setattr(entry.base,'audit_trial',cpu_audit)
    monkeypatch.setattr(sys,'argv',['resume','--output',str(output),'--reason','injected external stop'])
    retained_evidence_space(output)
    entry.main()
    archived=output/'interruptions/fixture-job/attempt-001'
    for name,sha in before.items():
        assert inventory(archived)[name]==sha
    assert json.loads((source/'resume.json').read_text())['resumed_after_epoch']==1
    assert json.loads((output/'ACTIVE_RUN.json').read_text())['status']=='completed'
    assert json.loads((output/'audits/fixture-job.json').read_text())['audit']['objective_and_optimizer_trajectory_verified']
    assert json.loads((output/'selection.json').read_text())['selections'][0]['status']=='selected'


def test_recovery_entrypoint_rejects_live_worker_lock(tmp_path,monkeypatch):
    import sys
    from scripts import run_tabular_development_resumable as entry
    output=tmp_path/'grid'; output.mkdir()
    monkeypatch.setattr(sys,'argv',['resume','--output',str(output),'--reason','external stop'])
    with entry.base.execution_lock(output):
        with pytest.raises(OSError):
            entry.main()
    assert not (output/'execution-amendments').exists()
