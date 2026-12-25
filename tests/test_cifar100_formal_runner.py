"""New terminal-data and epoch-transaction paths, using engineering fixtures."""
import hashlib
import io
import json
import pickle
import tarfile

import numpy as np
import pytest
import torch

from libmoon.model import cifar100_runner as runner
from libmoon.problem.mtl.loaders import cifar100_test as official
from libmoon.problem.mtl.loaders.cifar100_loader import CIFAR100Tasks, file_digest


@pytest.fixture
def data(tmp_path):
    root=tmp_path/'data';root.mkdir()
    fine=np.repeat(np.arange(100),2);tasks=fine//5
    images=np.random.default_rng(31).integers(0,256,(200,3,32,32),dtype=np.uint8)
    np.savez_compressed(root/'training.npz',images=images,fine=fine,task_ids=tasks,
        local_labels=fine%5,train_indices=np.arange(0,200,2),val_indices=np.arange(1,200,2))
    metadata=dict(schema='libmoon.cifar100.coarse20.v1',split_seed=11,
        training_sha256=file_digest(root/'training.npz'),task_classes=np.arange(100).reshape(20,5).tolist(),
        mean=[.4,.5,.6],std=[.2,.3,.4],statistics_split='train_only')
    (root/'tasks.json').write_text(json.dumps(metadata),encoding='utf-8')
    return root,CIFAR100Tasks(root),CIFAR100Tasks(root,'val')


def config(method='ls'):
    return dict(run_id='engineering-'+method,method=method,seed=20,epochs=3,per_task_batch=5,
        milestone_epochs=[2,3],validation_epochs=[3],execution_identity='explicit-unit-fixture',formal_training=False)


def test_official_test_mapping_preparation_separate_and_immutable(tmp_path,monkeypatch):
    training=tmp_path/'training';training.mkdir()
    mapping=np.random.default_rng(7).permutation(100).reshape(20,5)
    fine=np.repeat(np.arange(100),100);task_of=np.empty(100,dtype=np.int64)
    for task,classes in enumerate(mapping):task_of[classes]=task
    payload={b'data':np.zeros((10000,3072),dtype=np.uint8),b'fine_labels':fine.tolist(),b'coarse_labels':task_of[fine].tolist()}
    archive=tmp_path/'fixture.tar.gz'
    encoded=pickle.dumps(payload)
    with tarfile.open(archive,'w:gz') as tar:
        item=tarfile.TarInfo('cifar-100-python/test');item.size=len(encoded);tar.addfile(item,io.BytesIO(encoded))
    # Fixture hash substitution is local to this test; production always uses official MD5.
    monkeypatch.setattr(official,'CIFAR100_MD5',file_digest(archive,'md5'))
    metadata=dict(schema='libmoon.cifar100.coarse20.v1',statistics_split='train_only',archive_sha256=file_digest(archive),
        task_classes=mapping.tolist(),mean=[.4,.5,.6],std=[.2,.3,.4])
    path=training/'tasks.json';path.write_text(json.dumps(metadata));before=file_digest(path)
    target=tmp_path/'test'
    result=official.prepare_cifar100_test(training,target,archive=archive)
    dataset=official.CIFAR100OfficialTest(target,expected_training_metadata_sha256=before)
    assert len(dataset)==10000 and [len(x) for x in dataset.task_indices]==[500]*20
    assert np.array_equal(np.asarray(dataset.task_classes)[dataset.task_ids,dataset.labels],fine)
    assert dataset.metadata['mean']==metadata['mean'] and file_digest(path)==before
    assert result['training_metadata_sha256']==before
    with pytest.raises(FileExistsError):official.prepare_cifar100_test(training,target,archive=archive)
    broken=dict(payload);broken[b'coarse_labels']=np.zeros(10000,dtype=np.int64)
    with pytest.raises(ValueError,match='mapping'):official._decode_test(broken,metadata)
    with pytest.raises(ValueError,match='binding'):official.CIFAR100OfficialTest(target,expected_training_metadata_sha256='wrong')


@pytest.mark.parametrize('method',['ls','famo'])
def test_runner_interrupted_epoch_rolling_milestones_and_full_resume(data,tmp_path,method):
    root,train,val=data;cfg=config(method)
    control=tmp_path/'control';interrupted=tmp_path/'interrupted'
    expected=runner.run_cifar100(cfg,root,control)
    def stop(event):
        if event['global_update']==2:raise RuntimeError('simulated interruption after real update')
    with pytest.raises(RuntimeError,match='simulated'):
        runner.run_cifar100(cfg,root,interrupted,on_update=stop)
    assert runner._read(interrupted/'CURRENT.json')['epoch']==1
    original_failures=list((interrupted/'attempts').glob('*.failure.json'))
    assert len(original_failures)==1
    actual=runner.run_cifar100(cfg,root,interrupted,resume=True)
    a=torch.load(control/'milestones/epoch-003.pt',map_location='cpu',weights_only=True)
    b=torch.load(interrupted/'milestones/epoch-003.pt',map_location='cpu',weights_only=True)
    assert runner._same(a,b)
    assert actual['final_model_digest']==expected['final_model_digest']
    assert actual['work_accounting']['committed_model_updates']==3
    assert actual['work_accounting']['durably_observed_model_updates']==4
    assert actual['work_accounting']['extra_observed_updates']==1
    assert actual['work_accounting']['extra_observed_training_visits']==100
    assert len(list(interrupted.glob('rolling-*.pt')))==2
    assert all(p.exists() for p in original_failures)
    before={str(p):file_digest(p) for p in interrupted.rglob('*') if p.is_file() and p.name!='runner.lock'}
    runner.run_cifar100(cfg,root,interrupted,resume=True)
    assert all(file_digest(p)==digest for p,digest in before.items())


def test_checkpoint_commit_crash_keeps_previous_slot_recoverable(data,tmp_path,monkeypatch):
    root,_,_=data;cfg=config();out=tmp_path/'commit-crash';original=runner._write
    def fail_pointer(path,value,**kwargs):
        if str(path).endswith('CURRENT.json') and value['epoch']==2:raise RuntimeError('simulated pointer commit failure')
        return original(path,value,**kwargs)
    monkeypatch.setattr(runner,'_write',fail_pointer)
    with pytest.raises(RuntimeError,match='pointer'):runner.run_cifar100(cfg,root,out)
    current=runner._read(out/'CURRENT.json')
    assert current['epoch']==1 and file_digest(out/current['checkpoint'])==current['checkpoint_sha256']
    assert (out/'milestones/epoch-002.pt').exists()
    monkeypatch.setattr(runner,'_write',original)
    result=runner.run_cifar100(cfg,root,out,resume=True)
    assert result['global_updates']==3 and result['work_accounting']['extra_observed_updates']==1


def test_final_roster_consumption_reuses_completed_evaluations(data,tmp_path,monkeypatch):
    root,_,val=data;cfg=config();out=tmp_path/'run'
    runner.run_cifar100(cfg,root,out)
    roster=tmp_path/'roster.json';expected=[dict(id=cfg['run_id'],method='ls',seed=20,epochs=3)]
    with pytest.raises(ValueError,match='Incomplete'):runner.fixed_final_roster([],roster,expected_runs=expected)
    runner.fixed_final_roster([out],roster,expected_runs=expected)
    destination=tmp_path/'test-fixture-evaluation'
    first=runner.evaluate_final_roster(roster,None,destination,training_metadata_sha256='fixture',dataset=val)
    assert not first['official_test_used'] and first['results'][0]['metrics']['per_task_count']==[5]*20
    def no_repeat(*args,**kwargs):raise AssertionError('Completed evaluation must not run again')
    monkeypatch.setattr(runner,'evaluate_cifar100',no_repeat)
    second=runner.evaluate_final_roster(roster,None,destination,training_metadata_sha256='fixture',dataset=val,resume=True)
    assert first['results']==second['results']
    with pytest.raises(ValueError,match='already'):
        runner.evaluate_final_roster(roster,None,tmp_path/'second-consumption',training_metadata_sha256='fixture',dataset=val)
    with pytest.raises(ValueError,match='formal'):
        runner.evaluate_final_roster(roster,None,tmp_path/'real-test-forbidden',training_metadata_sha256='fixture')


def test_disabled_candidate_cannot_dispatch(tmp_path):
    plan=tmp_path/'candidate.json';plan.write_text(json.dumps(dict(can_dispatch=False,formal_training_authorized=False)))
    with pytest.raises(ValueError,match='not enabled'):runner.execute_cifar100_queue(plan,tmp_path/'queue')
    assert not (tmp_path/'queue').exists()
