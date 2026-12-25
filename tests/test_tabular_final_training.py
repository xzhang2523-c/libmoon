import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.prepare_formal_evaluation import digest
from scripts.prepare_tabular_evaluation import build_plan
from scripts.tabular_checkpoint import dataset_identity
from scripts.tabular_test_evaluation import score_checkpoint, audit_test
import scripts.tabular_final_training as final


def fixture(scheme):
    torch.set_num_threads(1)
    config=json.loads((Path(__file__).resolve().parents[1]/'docs/evaluation_protocol.json').read_text())['tabular']
    config.update(device='cpu',batch_size=4,max_development_epochs=2,datasets=[{'id':'credit'}],schemes=[scheme])
    development=dict(config=config)
    selection=[dict(dataset='credit',scheme=scheme,status='selected',learning_rate=.001,epoch=2)]
    plan=build_plan(development,selection);plan['preparation_digest']=digest(plan)
    train=SimpleNamespace(split='train',x=torch.randn(8,3),y=torch.tensor([0,1]*4),s=torch.tensor([0,0,1,1]*2),
                          row_indices=np.arange(8),feature_names=['a','b','c'])
    val=copy.copy(train);val.split='val';val.row_indices=np.arange(8)+100;val.x=torch.randn(8,3)
    return plan,plan['jobs'][0],train,val


@pytest.mark.parametrize('scheme',['preference_conditioned','independent_fixed_preference_bank'])
def test_selected_training_full_trajectory_then_fixed_test_scoring(tmp_path,scheme):
    plan,job,train,val=fixture(scheme);folder=tmp_path/'train'
    result=final.train_final(plan,job['job_id'],folder,train=train,validation=val,protocol_digest='final-fixture')
    assert result['status']=='completed' and result['completed_epochs']==2
    assert result['completed_optimizer_updates']==4*job['model_count']
    assert result['validation_forward_examples']==result['test_forward_examples']==0
    audit=final.audit_final_training(plan,job['job_id'],folder,train=train,validation=val,protocol_digest='final-fixture')
    assert audit['full_trajectory_verified'] and len(audit['completed_epoch_trajectory_audits'])==2
    test=copy.copy(val);test.split='test';test.row_indices=np.arange(8)+200
    config=plan['config'];prefs=[[p,1-p] for p in config['preference_first_coordinates']]
    kwargs=dict(test=test,expected_test_identity=dataset_identity(test),expected_protocol_digest='final-fixture',
                expected_data_identity={'train':dataset_identity(train),'val':dataset_identity(val)},
                expected_training=dict(seed=100,epoch_completed=2,batch_size=4,scheme=scheme,preferences=prefs,learning_rate=.001),
                evaluation_seeds=config['evaluation_seeds'])
    checkpoint=folder/'epoch-002/checkpoint';output=tmp_path/'test-score'
    score_checkpoint(checkpoint,output,**kwargs)
    assert audit_test(output,checkpoint,**kwargs)['status']=='test_evidence_validated'


def test_partial_failure_preserved_with_no_completed_trial_claim(tmp_path,monkeypatch):
    plan,job,train,val=fixture('independent_fixed_preference_bank');original=final.train_epoch;calls=0
    def interrupt(*args,**kwargs):
        nonlocal calls
        calls+=1
        if calls==2:
            recorder=kwargs['on_batch']
            def callback(batch):
                recorder(batch)
                raise RuntimeError('injected failure after completed update')
            kwargs['on_batch']=callback
        return original(*args,**kwargs)
    monkeypatch.setattr(final,'train_epoch',interrupt)
    folder=tmp_path/'failed'
    result=final.train_final(plan,job['job_id'],folder,train=train,validation=val,protocol_digest='final-fixture')
    assert result['status']=='algorithm_error' and result['completed_optimizer_updates']==3
    audited=final.audit_final_training(plan,job['job_id'],folder,train=train,validation=val,protocol_digest='final-fixture')
    assert audited['status']=='partial_training_evidence_validated' and not audited['full_trajectory_verified']
    assert (folder/'epoch-001/train-00.npz').exists() and (folder/'partial-training.npz').exists()


@pytest.mark.parametrize('damage',['budget','split','checksum'])
def test_unauthorized_configuration_rejected_before_training(tmp_path,damage):
    plan,job,train,val=fixture('preference_conditioned')
    if damage=='budget':
        job['epochs']=1
        plan['preparation_digest']=digest({k:v for k,v in plan.items() if k!='preparation_digest'})
    elif damage=='split':val.split='test'
    else:plan['config']['batch_size']=3
    with pytest.raises(ValueError):
        final.train_final(plan,job['job_id'],tmp_path/'forbidden',train=train,validation=val,protocol_digest='final-fixture')
    assert not (tmp_path/'forbidden').exists()
