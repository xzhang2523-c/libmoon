import numpy as np
import pytest
import torch
from types import SimpleNamespace

from scripts.audit_tabular_training import audit_trace
from scripts.tabular_training import initialized_network, train_epoch
from scripts.tabular_trial import save_batches
from libmoon.problem.mtl.objectives import BinaryCrossEntropyLoss, DEOHyperbolicTangentRelaxation


@pytest.fixture
def recorded(tmp_path):
    dataset = SimpleNamespace(x=torch.arange(21,dtype=torch.float32).reshape(7,3)/21,
                              y=torch.tensor([0,1,0,1,0,1,0]), s=torch.tensor([0,0,1,1,0,0,1]),
                              row_indices=np.arange(7)+200)
    model=initialized_network(3,73); optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    batches=[]
    train_epoch(model,optimizer,dataset,[BinaryCrossEntropyLoss(),DEOHyperbolicTangentRelaxation()],
                seed=73,epoch=2,batch_size=3,on_batch=batches.append)
    path=tmp_path/'trace.npz';save_batches(path,batches)
    return path,dataset,batches


def audit(recorded,**kwargs):
    path,data,_=recorded
    return audit_trace(path,row_indices=data.row_indices,seed=73,epoch=2,batch_size=3,**kwargs)


def test_actual_trace_and_partial_last_batch(recorded):
    report=audit(recorded)
    assert report['completed_optimizer_updates']==3 and report['completed_training_examples']==7


def test_failure_prefix_cannot_pass_as_full_epoch(recorded):
    path,_,batches=recorded;save_batches(path,batches[:1])
    assert audit(recorded,partial=True)['completed_training_examples']==3
    with pytest.raises(ValueError,match='batch count'):audit(recorded)


@pytest.mark.parametrize('damage',['rows','batch_sizes','preferences','objectives','scalar','nan','shape','missing','duplicate_prefix'])
def test_trace_tampering_rejected(recorded,damage):
    path,_,_=recorded
    with np.load(path) as saved:arrays={k:saved[k] for k in saved.files}
    if damage=='rows':arrays['row_indices']=arrays['row_indices'][::-1]
    elif damage=='batch_sizes':arrays['batch_rows']=np.array([3,2,2])
    elif damage=='preferences':arrays['preferences']=arrays['preferences'][::-1]
    elif damage=='objectives':arrays['objectives'][0,:]+=1
    elif damage=='scalar':arrays['scalar_losses'][0]+=1
    elif damage=='nan':arrays['objectives'][0,0]=np.nan
    elif damage=='shape':arrays['scalar_losses']=arrays['scalar_losses'][:,None]
    elif damage=='missing':del arrays['preferences']
    else:arrays['row_indices'][3:6]=arrays['row_indices'][:3]
    np.savez_compressed(path,**arrays)
    with pytest.raises(ValueError):audit(recorded)


def test_fixed_preference_is_distinct_from_random_stream(recorded):
    with pytest.raises(ValueError,match='preference sequence'):
        audit(recorded,fixed_preference=[.5,.5])
