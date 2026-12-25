import copy
import json

import numpy as np
import pytest

from pathlib import Path
import runpy

fixture = runpy.run_path(str(Path(__file__).with_name('test_tabular_final_training.py')))['fixture']
from scripts.tabular_checkpoint import dataset_identity
import scripts.tabular_final_pipeline as pipeline
import scripts.tabular_final_training as training


def arguments(tmp_path,scheme):
    plan,job,train,val=fixture(scheme)
    test=copy.copy(val);test.split='test';test.row_indices=np.arange(8)+200
    output=tmp_path/'final'
    def gated_loader():
        receipt=json.loads((output/'training-audit.json').read_text())
        assert receipt['audit']['full_trajectory_verified']
        return test
    return plan,job['job_id'],output,dict(train=train,validation=val,load_test=gated_loader,
          expected_test_identity=dataset_identity(test),protocol_digest='pipeline-fixture',device='cpu')


@pytest.mark.parametrize('scheme',['preference_conditioned','independent_fixed_preference_bank'])
def test_full_pipeline_test_gate_resume_without_retraining_and_summary_tamper(tmp_path,monkeypatch,scheme):
    plan,job,output,kwargs=arguments(tmp_path,scheme)
    result=pipeline.execute_selected_trial(plan,job,output,**kwargs)
    assert result['status']=='completed' and result['test_predictions_executed']
    assert result['cpu_prediction_replay']['threshold_class_changes']==0
    def forbidden(*args,**kwargs):raise AssertionError('Completed trial must be preserved')
    monkeypatch.setattr(pipeline,'train_final',forbidden)
    kwargs['load_test']=forbidden
    assert pipeline.execute_selected_trial(plan,job,output,**kwargs)==result
    changed=copy.deepcopy(result);changed['test_metrics']['test_hv']=999.
    (output/'result.json').write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='summary differs'):
        pipeline.execute_selected_trial(plan,job,output,**kwargs)


def test_training_failure_never_calls_test_loader(tmp_path,monkeypatch):
    plan,job,output,kwargs=arguments(tmp_path,'preference_conditioned')
    def fail(*args,**kwargs):raise RuntimeError('injected training error')
    monkeypatch.setattr(training,'train_epoch',fail)
    def forbidden():raise AssertionError('Failed training may not inspect test')
    kwargs['load_test']=forbidden
    result=pipeline.execute_selected_trial(plan,job,output,**kwargs)
    assert result['status']=='algorithm_error' and result['test_metrics'] is None
    assert not (output/'test').exists() and not result['test_predictions_executed']


def test_resume_after_scores_saved_does_not_rescore_or_retrain(tmp_path,monkeypatch):
    plan,job,output,kwargs=arguments(tmp_path,'preference_conditioned')
    score=pipeline.score_checkpoint
    def interrupted(*args,**kw):
        score(*args,**kw)
        raise RuntimeError('injected external interruption after committed scoring')
    monkeypatch.setattr(pipeline,'score_checkpoint',interrupted)
    with pytest.raises(RuntimeError,match='external interruption'):
        pipeline.execute_selected_trial(plan,job,output,**kwargs)
    before=pipeline.sha(output/'test/test.npz')
    def forbidden(*args,**kw):raise AssertionError('No duplicate training/scoring')
    monkeypatch.setattr(pipeline,'score_checkpoint',forbidden)
    monkeypatch.setattr(pipeline,'train_final',forbidden)
    result=pipeline.execute_selected_trial(plan,job,output,**kwargs)
    assert result['status']=='completed' and pipeline.sha(output/'test/test.npz')==before
