import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.benchmark_vlmop1 import write_json
from scripts.tabular_checkpoint import dataset_identity, save_checkpoint
from scripts.tabular_training import initialized_network
from scripts.tabular_test_evaluation import audit_test, checkpoint_hashes, metrics, score_checkpoint


def setup(tmp_path, scheme='preference_conditioned', absent_group=False):
    torch.set_num_threads(1)
    prefs=[[.05+.09*i, 1-(.05+.09*i)] for i in range(11)]
    train=SimpleNamespace(split='train',x=torch.randn(8,3),y=torch.tensor([0,1]*4),
                          s=torch.tensor([0,0,1,1]*2),row_indices=np.arange(8),feature_names=['a','b','c'])
    val=copy.copy(train);val.split='val';val.row_indices=np.arange(8)+100
    test=copy.copy(train);test.split='test';test.row_indices=np.arange(8)+200;test.x=torch.randn(8,3)
    if absent_group:test.s=torch.zeros(8,dtype=torch.long)
    models=[initialized_network(3,100,'cpu') for _ in range(1 if scheme=='preference_conditioned' else 11)]
    # Zero fixture weights exercise the exact logit=0 positive classification boundary.
    for model in models:
        with torch.no_grad():
            for parameter in model.parameters():parameter.zero_()
    optimizers=[torch.optim.Adam(m.parameters(),lr=.001) for m in models]
    data={'train':dataset_identity(train),'val':dataset_identity(val)}
    training=dict(seed=100,epoch_completed=1,batch_size=3,scheme=scheme,preferences=prefs,learning_rate=.001)
    checkpoint=tmp_path/'checkpoint'
    save_checkpoint(checkpoint,models,optimizers,epoch_completed=1,seed=100,batch_size=3,scheme=scheme,
                    preferences=prefs,data_identity=data,protocol_digest='fixture-final')
    kwargs=dict(test=test,expected_test_identity=dataset_identity(test),expected_protocol_digest='fixture-final',
                expected_data_identity=data,expected_training=training,evaluation_seeds=[100,101,102,103,104])
    return checkpoint,kwargs


@pytest.mark.parametrize('scheme',['preference_conditioned','independent_fixed_preference_bank'])
@pytest.mark.parametrize('absent_group',[False,True])
def test_complete_bank_scoring_metrics_checkpoint_replay_and_undefined(tmp_path,scheme,absent_group):
    checkpoint,kwargs=setup(tmp_path,scheme,absent_group);output=tmp_path/'test-score'
    before=checkpoint_hashes(checkpoint)
    report=score_checkpoint(checkpoint,output,**kwargs)
    assert before==checkpoint_hashes(checkpoint)
    assert report['used_for_selection'] is False and report['test_forward_examples']==88
    assert (report['test_hv'] is None)==absent_group
    assert report['reports'][0]['groups']['0']['selection_rate']==1.
    audited=audit_test(output,checkpoint,**kwargs)
    assert audited['checkpoint_predictions']=='exact' and audited['threshold_class_changes']==0
    portable=audit_test(output,checkpoint,portable=True,**kwargs)
    assert portable['max_absolute_logit_error']==0
    with pytest.raises(FileExistsError):score_checkpoint(checkpoint,output,**kwargs)


@pytest.mark.parametrize('damage',['wrong_split','wrong_identity','development_seed'])
def test_reject_wrong_data_or_seed_before_output(tmp_path,damage):
    checkpoint,kwargs=setup(tmp_path);output=tmp_path/'forbidden'
    if damage=='wrong_split':kwargs['test'].split='val'
    elif damage=='wrong_identity':kwargs['test'].x[0,0]+=1
    else:kwargs['expected_training']['seed']=10
    with pytest.raises(ValueError):score_checkpoint(checkpoint,output,**kwargs)
    assert not output.exists()


def test_consistently_rewritten_predictions_and_metrics_rejected_by_checkpoint(tmp_path):
    import json
    import hashlib
    checkpoint,kwargs=setup(tmp_path);output=tmp_path/'test-score'
    score_checkpoint(checkpoint,output,**kwargs)
    with np.load(output/'test.npz') as saved:arrays={k:saved[k] for k in saved.files}
    arrays['logits']-=1
    np.savez_compressed(output/'test.npz',**arrays)
    write_json(output/'test-metrics.json',metrics(arrays['logits'],arrays['labels'],arrays['sensitive']))
    metadata=json.loads((output/'COMPLETE.json').read_text())
    metadata['artifact_sha256']={name:hashlib.sha256((output/name).read_bytes()).hexdigest() for name in ['test.npz','test-metrics.json']}
    write_json(output/'COMPLETE.json',metadata)
    with pytest.raises(ValueError,match='checkpoint predictions differ'):audit_test(output,checkpoint,**kwargs)
