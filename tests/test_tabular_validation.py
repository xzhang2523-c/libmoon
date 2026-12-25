from types import SimpleNamespace
import itertools
import numpy as np
import pytest
import torch
from scripts.tabular_validation import evaluate_validation,select_configuration


class FixedLogits(torch.nn.Module):
    def __init__(self):
        super().__init__();self.anchor=torch.nn.Parameter(torch.zeros(1))
    def forward(self,x,prefs):return {'logits':x[:,0]+self.anchor*0}


def data():
    # Both label classes exist in both groups; the last batch has one row.
    return SimpleNamespace(split='val',x=torch.tensor([[-2.],[2.],[2.],[-2.],[-1.]]),
                           y=torch.tensor([0.,1.,0.,1.,0.]),s=torch.tensor([0,0,1,1,0]),row_indices=np.arange(5)+50)


def test_whole_split_metrics_not_unweighted_batch_means_and_modes_restored():
    model=FixedLogits();dataset=data();prefs=[[.2,.8],[.8,.2]]
    result=evaluate_validation([model],dataset,prefs,batch_size=2)
    assert model.training
    expected=torch.nn.functional.binary_cross_entropy_with_logits(dataset.x[:,0],dataset.y).item()
    assert result['mean_bce']==pytest.approx(expected)
    assert result['reports'][0]['equalized_odds_difference']==1
    assert result['reports'][0]['balanced_accuracy']==pytest.approx((.5+2/3)/2)
    assert result['selection_hv']==0
    assert result['validation_forward_examples']==10
    model.eval();evaluate_validation([model],dataset,prefs,batch_size=5);assert not model.training
    bank=evaluate_validation([FixedLogits(),FixedLogits()],dataset,prefs,batch_size=4)
    np.testing.assert_array_equal(bank['logits'],result['logits'])


def test_missing_group_class_is_undefined_not_zero_gap():
    dataset=data();dataset.s=torch.zeros(5,dtype=torch.long)
    result=evaluate_validation([FixedLogits()],dataset,[[.5,.5]])
    assert result['selection_hv'] is None and result['selection_status']=='undefined_group_condition'


@pytest.mark.parametrize('split',['train','test'])
def test_selection_never_evaluates_other_splits(split):
    dataset=data();dataset.split=split
    with pytest.raises(ValueError,match='validation split'):
        evaluate_validation([FixedLogits()],dataset,[[.5,.5]])


def grid():
    return [dict(dataset='credit',scheme='bank',phase='development',split='val',seed=s,learning_rate=lr,epoch=e,
                 status='completed',selection_hv=.5,mean_bce=.4)
            for s,lr,e in itertools.product([10,11],[.001,.003],[1,2])]


def select(records):
    return select_configuration(records,dataset='credit',scheme='bank',seeds=[10,11],learning_rates=[.001,.003],max_epochs=2)


def test_joint_selection_ties_and_complete_seed_means():
    records=grid();result=select(records)
    assert result['epoch']==1 and result['learning_rate']==.001
    for r in records:
        if r['epoch']==2 and r['learning_rate']==.003:r['mean_bce']=.3
    assert select(records)['epoch']==2 and select(records)['learning_rate']==.003
    for r in records:
        if r['learning_rate']==.003:r['status']='algorithm_error'
    assert select(records)['learning_rate']==.001
    for r in records:r['status']='not_run_after_failure'
    assert select(records)['status']=='development_failed'


@pytest.mark.parametrize('damage',['missing','duplicate','test','final_seed'])
def test_incomplete_or_contaminated_selection_rejected(damage):
    records=grid()
    if damage=='missing':records.pop()
    elif damage=='duplicate':records.append(records[0])
    elif damage=='test':records[0]['split']='test'
    else:records[0]['seed']=100
    with pytest.raises(ValueError):select(records)
