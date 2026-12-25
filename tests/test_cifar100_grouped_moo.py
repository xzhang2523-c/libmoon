import numpy as np
import pytest
import torch

from libmoon.model.cifar100 import CIFAR100MultiHead
from libmoon.model.cifar100_grouped_moo import (
    ANIMALS_PEOPLE, PLANTS_OBJECTS_SCENES, CIFAR100GroupedMOO, group_losses,
)
from libmoon.problem.mtl.loaders.cifar100_loader import image_transform


class BalancedRows:
    split='train'
    n_tasks=20
    def __init__(self):
        self.images=np.random.default_rng(71).integers(0,256,size=(20,3,32,32),dtype=np.uint8)
        self.labels=np.arange(20,dtype=np.int64)%5
        self.task_indices=[np.array([i],dtype=np.int64) for i in range(20)]
        self.source_indices=np.arange(20,dtype=np.int64)
    def __len__(self):return 20
    def batch(self,indices,*,augment=False,generator=None):
        return (image_transform(self.images[indices],[.5]*3,[.25]*3,augment=augment,generator=generator),
                torch.as_tensor(indices,dtype=torch.long),torch.from_numpy(self.labels[indices]))


def trainer(method):
    torch.manual_seed(12)
    model=CIFAR100MultiHead(architecture='cifar100_coarse20_gn16_32_64.v1')
    return CIFAR100GroupedMOO(method,3,None if method=='mgda' else [.5,.5],device='cpu',per_task_batch=1,model=model)


def test_groups_match_semantic_partition_and_means():
    assert sorted(ANIMALS_PEOPLE+PLANTS_OBJECTS_SCENES)==list(range(20))
    x=torch.arange(20,dtype=torch.float64)
    y=group_losses(x)
    assert y.tolist()==[sum(ANIMALS_PEOPLE)/10,sum(PLANTS_OBJECTS_SCENES)/10]


@pytest.mark.parametrize('method',['ls','tche','pmgda','mgda','epo'])
def test_complete_epoch_checkpoint_matches_next_real_update(tmp_path,method):
    torch.set_num_threads(1)
    data=BalancedRows();original=trainer(method)
    initial=[p.detach().clone() for p in original.model.parameters()]
    first=original.train_epoch(data)
    assert first['new_updates']==1 and any(not torch.equal(a,b) for a,b in zip(initial,original.model.parameters()))
    path=tmp_path/(method+'.pt');original.save_checkpoint(path,context={'experiment':'fixture'})
    expected=original.train_epoch(data)
    restored=trainer(method);restored.load_checkpoint(path,expected_context={'experiment':'fixture'})
    actual=restored.train_epoch(data)
    assert expected['batch_order_sha256']==actual['batch_order_sha256']
    assert expected['augmentation_stream_sha256']==actual['augmentation_stream_sha256']
    assert expected['task_losses']==actual['task_losses']
    assert all(torch.equal(a,b) for a,b in zip(original.model.parameters(),restored.model.parameters()))
    assert original.group_diagnostics==restored.group_diagnostics
    if method=='pmgda':
        assert actual['group_gradient_reverse_calls']==2


def test_invalid_group_partition_and_preference_are_rejected():
    with pytest.raises(ValueError):group_losses(torch.ones(20),([0],[1]))
    with pytest.raises(ValueError):CIFAR100GroupedMOO('ls',0,[0.,1.])
    with pytest.raises(ValueError,match='no preference'):CIFAR100GroupedMOO('mgda',0,[.5,.5])


@pytest.mark.parametrize('method',['mgda','epo'])
def test_full_parameter_core_and_actual_adam_update(method):
    from scipy.optimize import linprog
    from libmoon.model.cifar100_training import task_losses
    torch.set_num_threads(1)
    data=BalancedRows();actual=trainer(method);reference=trainer(method)
    x,t,y=data.batch(np.arange(20))
    losses=group_losses(task_losses(reference.model,x,t,y))
    params=list(reference.model.parameters())
    rows=[]
    for loss in losses:
        grads=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        rows.append(torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                               for p,g in zip(params,grads)]).detach().double())
    jac=torch.stack(rows)
    # Private heads of the other group have zero derivatives, but remain in
    # the optimization space. Their own group must receive a real gradient.
    shared=sum(p.numel() for p in reference.model.shared.parameters())
    assert torch.count_nonzero(jac[:,shared:])>0
    event=actual.step(x,t,y)
    alpha=torch.tensor(event['alpha'],dtype=losses.dtype)
    if method=='mgda':
        difference=jac[0]-jac[1]
        a=float(torch.clamp(-(jac[1]@difference)/(difference@difference),0,1))
        assert np.allclose(event['alpha'],[a,1-a],rtol=1e-6,atol=1e-7)
    else:
        lp=actual.epo.epo_lp_arr[0]
        inputs=lp.last_lp_data
        solution=linprog(inputs['objective'],A_ub=inputs['inequalities'],b_ub=inputs['bounds'],
                         A_eq=inputs['equality'],b_eq=inputs['target'],bounds=[(None,None)]*2,
                         method='highs')
        assert solution.success
        assert np.isclose(inputs['objective']@np.array(event['alpha']),solution.fun,rtol=1e-6,atol=1e-7)
        assert np.allclose(lp.r,1/np.array(actual.preference))
        assert lp.last_status=='optimal' and lp.failure_count==0
    reference.optimizer.zero_grad(set_to_none=True)
    (alpha*losses).sum().backward();reference.optimizer.step()
    for a,b in zip(actual.model.parameters(),reference.model.parameters()):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert event['group_gradient_reverse_calls']==2 and event['model_backwards']==3
