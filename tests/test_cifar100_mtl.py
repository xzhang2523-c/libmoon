"""Known-task routing, method semantics and complete stochastic epoch recovery."""
import copy
import hashlib
import json

import numpy as np
import pytest
import torch
from torch import nn

from libmoon.model.cifar100 import CIFAR100MultiHead
from libmoon.model.cifar100_training import CIFAR100Trainer, task_losses, cpu_state
from libmoon.model.cifar100_predictor import save_cifar100_bundle,CIFAR100Predictor
from libmoon.problem.mtl.loaders.cifar100_loader import CIFAR100Tasks,image_transform


class TinyTasks(nn.Module):
    architecture='test_only_tiny_tasks.v1'
    n_tasks=20
    n_classes=5
    def __init__(self):
        super().__init__();self.shared=nn.Linear(3,4)
        self.heads=nn.ModuleList([nn.Linear(4,5) for _ in range(20)])
    def forward(self,x,t):
        f=self.shared(x.mean((2,3)));out=f.new_zeros((len(x),5))
        for task,head in enumerate(self.heads):
            mask=t==task
            if mask.any():out[mask]=head(f[mask])
        return out


@pytest.fixture
def task_data(tmp_path):
    rng=np.random.default_rng(9);fine=np.repeat(np.arange(100),2);tasks=fine//5
    images=rng.integers(0,256,(200,3,32,32),dtype=np.uint8)
    np.savez_compressed(tmp_path/'training.npz',images=images,fine=fine,task_ids=tasks,
        local_labels=fine%5,train_indices=np.arange(0,200,2),val_indices=np.arange(1,200,2))
    m=dict(schema='libmoon.cifar100.coarse20.v1',split_seed=11,
        training_sha256=hashlib.sha256((tmp_path/'training.npz').read_bytes()).hexdigest(),
        task_classes=np.arange(100).reshape(20,5).tolist(),mean=[.4,.5,.6],std=[.2,.3,.4])
    (tmp_path/'tasks.json').write_text(json.dumps(m))
    return CIFAR100Tasks(tmp_path),CIFAR100Tasks(tmp_path,'val')


def same(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple)):return type(a) is type(b) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


def tiny(method,seed=20):
    torch.manual_seed(seed)
    return CIFAR100Trainer(method,seed,per_task_batch=5,model=TinyTasks())


@pytest.mark.parametrize('method',['nashmtl','sdmgrad'])
def test_new_stateful_routes_restore_primary_and_auxiliary_streams(task_data,tmp_path,method):
    data,_=task_data
    a=tiny(method,seed=0)
    a.train_epoch(data)
    a.save_checkpoint(tmp_path/'new-epoch1.pt')
    second=a.train_epoch(data)
    expected=a.state_dict()
    b=tiny(method,seed=0)
    b.load_checkpoint(tmp_path/'new-epoch1.pt')
    replay=b.train_epoch(data)
    assert same(expected,b.state_dict())
    assert second['batch_order_sha256']==replay['batch_order_sha256']
    assert second['augmentation_stream_sha256']==replay['augmentation_stream_sha256']
    assert b.core.updates==b.global_updates==2
    if method=='sdmgrad':
        assert second['auxiliary_order_sha256']==replay['auxiliary_order_sha256']
        assert second['auxiliary_augmentation_sha256']==replay['auxiliary_augmentation_sha256']
        assert second['total_sample_count']==300
        assert second['model_forwards']==3


def test_task_mapping_split_and_augmentation_pairing(task_data):
    train,val=task_data
    assert not set(train.source_indices)&set(val.source_indices)
    assert all(len(x)==5 for x in train.task_indices)
    assert np.array_equal(np.asarray(train.task_classes)[train.task_ids,train.labels],train.fine_labels)
    g=torch.Generator().manual_seed(42);h=torch.Generator().manual_seed(42)
    a=train.batch(np.arange(20),augment=True,generator=g)[0]
    b=train.batch(np.arange(20),augment=True,generator=h)[0]
    assert torch.equal(a,b) and torch.equal(g.get_state(),h.get_state())
    torch.rand(1000)
    assert torch.equal(train.batch(np.arange(20),augment=True,generator=g)[0],
                       train.batch(np.arange(20),augment=True,generator=h)[0])


def test_real_network_routing_and_portable_prediction(task_data,tmp_path):
    train,_=task_data;model=CIFAR100MultiHead();model.eval()
    ids=np.arange(19,-1,-1);rows=np.array([train.task_indices[t][0] for t in ids])
    x,t,_=train.batch(rows)
    with torch.no_grad():
        features=model.shared(x);expected=torch.stack([model.heads[int(t[i])](features[i]) for i in range(len(x))])
        actual=model(x,t)
    assert torch.equal(actual,expected)
    with pytest.raises(ValueError):model(x,t.float())
    save_cifar100_bundle(model,tmp_path/'bundle',data_metadata=train.metadata)
    loaded=CIFAR100Predictor.load(tmp_path/'bundle')
    result=loaded.predict(train.images[rows],train.task_ids[rows],batch_size=20)
    np.testing.assert_array_equal(result['logits'],actual.numpy())
    np.testing.assert_array_equal(result['fine_predictions'],np.asarray(train.task_classes)[ids,result['local_predictions']])
    with pytest.raises(ValueError):loaded.predict(train.images[rows],np.full(20,20))
    with pytest.raises(ValueError):image_transform(train.images[rows].astype(np.float32),[0]*3,[1]*3)


@pytest.mark.parametrize('method',['ls','mgda','pcgrad','famo','fairgrad'])
def test_complete_epoch_restore_and_same_next_augmented_epoch(task_data,tmp_path,method):
    data,_=task_data;a=tiny(method);context={'data':data.identity}
    first=a.train_epoch(data);a.save_checkpoint(tmp_path/'epoch1.pt',context=context)
    second=a.train_epoch(data);expected=a.state_dict(context)
    b=tiny(method);b.load_checkpoint(tmp_path/'epoch1.pt',expected_context=context)
    reproduced=b.train_epoch(data);actual=b.state_dict(context)
    assert same(expected,actual)
    for key in ['batch_order_sha256','augmentation_stream_sha256','task_losses','global_updates']:
        assert reproduced[key]==second[key]
    assert first['sample_count']==100 and first['new_updates']==1
    assert first['batch_order_sha256']!=second['batch_order_sha256']
    if method=='famo':assert b.core.updates==b.global_updates==2
    if method=='fairgrad':assert b.core.updates==b.global_updates==2
    if method in ['ls','famo']:assert first['task_gradient_reverse_calls']==0
    with pytest.raises(FileExistsError):b.save_checkpoint(tmp_path/'epoch1.pt',context=context)
    with pytest.raises(ValueError):b.load_checkpoint(tmp_path/'epoch1.pt',expected_context={'data':'different'})


@pytest.mark.parametrize('method',['ls','mgda','pcgrad','famo','fairgrad'])
def test_twenty_task_shared_private_gradient_semantics(task_data,method):
    data,_=task_data;trainer=tiny(method);reference=copy.deepcopy(trainer.model)
    x,t,y=data.batch(np.arange(len(data)));losses=task_losses(reference,x,t,y)
    params=list(reference.parameters());shared=list(reference.shared.parameters())
    task_grads=[torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True) for loss in losses]
    jac=np.stack([torch.cat([v.reshape(-1) for v in row[:2]]).numpy() for row in task_grads])
    captured={};original=trainer.optimizer.step
    def capture(*args,**kwargs):
        captured['grads']=[v.grad.clone() for v in trainer.model.parameters()]
        return original(*args,**kwargs)
    trainer.optimizer.step=capture
    event=trainer.step(x,t,y)
    if method in ['ls','mgda']:weights=np.asarray(event['alpha'])
    elif method in ['pcgrad','fairgrad']:weights=np.ones(20)
    else:weights=np.asarray(event['effective_loss_weights_before'])
    expected=[]
    for j,p in enumerate(params):
        expected.append(sum((float(weights[i])*row[j] if row[j] is not None else torch.zeros_like(p))
                            for i,row in enumerate(task_grads)))
    if method=='pcgrad':
        projected=jac.astype(np.float64).copy();original_j=projected.copy()
        for i,order in enumerate(event['projection_orders']):
            for j in order:
                inner=projected[i]@original_j[j];den=original_j[j]@original_j[j]
                if inner<0 and den>0:projected[i]-=inner/den*original_j[j]
        direction=projected.sum(0).astype(np.float32);offset=0
        for j,p in enumerate(shared):
            expected[j]=torch.from_numpy(direction[offset:offset+p.numel()].copy()).reshape_as(p);offset+=p.numel()
    if method=='famo':
        norm=torch.linalg.vector_norm(torch.cat([g.flatten() for g in expected[:2]]))
        coefficient=min(1.,float(1/(norm+1e-6)))
        expected[:2]=[g*coefficient for g in expected[:2]]
        assert trainer.core.updates==1 and event['jacobian_calls']==0
        assert event['model_forwards']==2
    if method=='fairgrad':
        direction=(torch.from_numpy(jac.T)*torch.tensor(event['fairgrad_weights'],dtype=torch.float32)[None,:]).sum(1)*20
        offset=0
        for j,p in enumerate(shared):
            expected[j]=direction[offset:offset+p.numel()].reshape_as(p);offset+=p.numel()
        norm=torch.linalg.vector_norm(torch.cat([g.flatten() for g in expected[:2]]))
        coefficient=min(1.,float(1/(norm+1e-6)))
        expected[:2]=[g*coefficient for g in expected[:2]]
        assert trainer.core.updates==1 and event['jacobian_calls']==1
        assert event['model_forwards']==1 and event['shared_task_multiplier']==20
    if method=='mgda':
        gram=jac.astype(np.float64)@jac.astype(np.float64).T
        direction=gram@weights;gap=float(weights@direction-direction.min())
        assert gap<1e-6 and weights.min()>=0 and abs(weights.sum()-1)<1e-6
    for got,wanted in zip(captured['grads'],expected):
        torch.testing.assert_close(got,wanted,rtol=3e-5,atol=2e-7)
    with pytest.raises(RuntimeError):trainer.state_dict()


def test_missing_tasks_are_not_imputed(task_data):
    data,_=task_data;trainer=tiny('famo')
    x,t,y=data.batch(data.task_indices[0])
    with pytest.raises(ValueError,match='every task'):trainer.step(x,t,y)
    assert trainer.global_updates==0 and trainer.core.updates==0
