from pathlib import Path
import runpy

import pytest

from scripts.benchmark_vlmop1 import write_json
from scripts.prepare_formal_evaluation import digest
from scripts.run_formal_evaluation import execution_lock
import scripts.recover_tabular_evaluation as recovery


def setup(tmp_path,monkeypatch):
    protocol={'plan':{'preparation_digest':'fixture-plan','jobs':[{'job_id':'fixture-job','status':'planned_not_executed'}]}}
    monkeypatch.setattr(recovery,'validate',lambda output:protocol)
    folder=tmp_path/'runs/fixture-job';folder.mkdir(parents=True)
    write_json(folder/'started.json',dict(job_id='fixture-job',plan_digest='fixture-plan',protocol_digest=digest(protocol)))
    return folder


def test_unfinished_training_archived_without_byte_loss(tmp_path,monkeypatch):
    folder=setup(tmp_path,monkeypatch);source=folder/'training';source.mkdir()
    (source/'partial.npz').write_bytes(b'original partial bytes')
    before=recovery.sha(source/'partial.npz')
    result=recovery.recover_stage(tmp_path,'fixture-job','training','Fixture desktop restart confirmed; process exited')
    assert not source.exists()
    archive=tmp_path/'interruptions/fixture-job/training/attempt-001'
    assert recovery.sha(archive/'partial.npz')==before
    assert result['unrecorded_interrupted_work']=='unknown'
    assert recovery.read(archive/'external-interruption.json')['available_files_sha256']=={'partial.npz':before}


def test_partial_score_recovery_preserves_completed_training(tmp_path,monkeypatch):
    folder=setup(tmp_path,monkeypatch)
    write_json(folder/'training/result.json',{'status':'completed'})
    train_hash=recovery.sha(folder/'training/result.json')
    write_json(folder/'training-audit.json',{'audit':{'full_trajectory_verified':True},'binding':{'training_result_sha256':train_hash}})
    (folder/'test').mkdir();(folder/'test/test.npz').write_bytes(b'partial scoring')
    result=recovery.recover_stage(tmp_path,'fixture-job','test','Fixture external power loss')
    assert result['completed_training_preserved']
    assert recovery.sha(folder/'training/result.json')==train_hash and not (folder/'test').exists()
    with pytest.raises(ValueError,match='Committed'):
        recovery.recover_stage(tmp_path,'fixture-job','training','Never repeat completed training')


@pytest.mark.parametrize('state',['terminal','committed_stage','live_lock','empty_reason'])
def test_unsafe_recovery_rejected(tmp_path,monkeypatch,state):
    folder=setup(tmp_path,monkeypatch);(folder/'training').mkdir()
    if state=='terminal':write_json(folder/'result.json',{})
    if state=='committed_stage':write_json(folder/'training/result.json',{})
    if state=='live_lock':
        with execution_lock(folder):
            with pytest.raises(OSError):recovery.recover_stage(tmp_path,'fixture-job','training','external cause')
    else:
        with pytest.raises(ValueError):recovery.recover_stage(tmp_path,'fixture-job','training','' if state=='empty_reason' else 'external cause')
    assert (folder/'training').exists() and not (tmp_path/'interruptions').exists()


def test_real_pipeline_external_interruption_archive_and_resume(tmp_path,monkeypatch):
    import scripts.tabular_final_pipeline as pipeline
    import scripts.tabular_final_training as training
    arguments=runpy.run_path(str(Path(__file__).with_name('test_tabular_final_pipeline.py')))['arguments']
    plan,job,_,kwargs=arguments(tmp_path,'preference_conditioned')
    protocol={'plan':plan};kwargs['protocol_digest']=digest(protocol)
    monkeypatch.setattr(recovery,'validate',lambda output:protocol)
    output=tmp_path/'runs'/job
    # Replace the fixture loader's original path-bound gate; pipeline itself is gated.
    import copy
    import numpy as np
    test=copy.copy(kwargs['validation']);test.split='test';test.row_indices=np.arange(8)+200
    kwargs['load_test']=lambda:test
    original=training.train_epoch
    def external(*args,**kw):raise KeyboardInterrupt('fixture external process interruption')
    monkeypatch.setattr(training,'train_epoch',external)
    with pytest.raises(KeyboardInterrupt):pipeline.execute_selected_trial(plan,job,output,**kwargs)
    assert not (output/'training/result.json').exists()
    initial=recovery.read(output/'training/initial/metadata.json')['models'][0]['parameter_sha256']
    archived=recovery.recover_stage(tmp_path,job,'training','Fixture external interruption identified by injected KeyboardInterrupt')
    monkeypatch.setattr(training,'train_epoch',original)
    result=pipeline.execute_selected_trial(plan,job,output,**kwargs)
    assert result['status']=='completed' and result['test_predictions_executed']
    assert recovery.read(output/'training/initial/metadata.json')['models'][0]['parameter_sha256']==initial
    assert recovery.read(__import__('pathlib').Path(archived['archive'])/'initial/metadata.json')['models'][0]['parameter_sha256']==initial
