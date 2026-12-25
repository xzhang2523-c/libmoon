"""Independent core optima, shared/private transport and complete new-path recovery."""
import copy
from decimal import Decimal,localcontext
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.optimize import linprog
import torch
from torch.nn import functional as F

from libmoon.model.multimnist_preference import (MultiMNISTPreferenceTrainer,TIMING_FIELDS,
                                                apply_full_parameter_direction)
from libmoon.problem.mtl.loaders.multimnist_preference_data import MultiMNISTRows,load_preference_development
from libmoon.solver.gradient.methods.epo_solver import EPOCore
from libmoon.solver.gradient.methods.pmgda_solver import PMGDACore


def same(a,b):
    if isinstance(a,torch.Tensor):
        assert isinstance(b,torch.Tensor) and torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            same(a[key],b[key])
    elif isinstance(a,(list,tuple)):
        assert type(a) is type(b) and len(a)==len(b)
        for first,second in zip(a,b):
            same(first,second)
    else:
        assert a==b


def numerical(state):
    state=copy.deepcopy(state)
    for row in state['history']:
        for key in TIMING_FIELDS:
            row.pop(key)
    return state


@pytest.fixture
def rows():
    rng=np.random.default_rng(701)
    return MultiMNISTRows(rng.integers(0,256,(5,1,36,36),dtype=np.uint8),
                          rng.integers(0,10,(5,2),dtype=np.int64))


@pytest.mark.parametrize('losses', [[1.2,.7],[1.,3.]])
def test_epo_full_gradient_core_against_independent_lp(losses):
    j=np.array([[2.,0.,5.,0.],[-1.,3.,0.,7.]])
    ray=np.array([.25,.75]);losses=np.array(losses)
    core=EPOCore(4,torch.tensor(ray[None,:],dtype=torch.float64))
    alpha=core.get_alpha(torch.tensor(j),torch.tensor(losses),0).numpy()
    # Reconstruct from the saved binary importance weights. At losses [1,3],
    # rounded float products look exactly balanced although the original real
    # products of binary inputs are not. Keep the tiny Ca half-space intact.
    with localcontext() as context:
        context.prec=100
        importance=[Decimal.from_float(float(value)) for value in core.epo_lp_arr[0].r]
        weighted=[Decimal.from_float(float(value))*r for value,r in zip(losses,importance)]
        probability=[value/sum(weighted) for value in weighted]
        logs=[(2*value).ln() for value in probability]
        gap=sum(p*value for p,value in zip(probability,logs))
        adjustment=[r*(value-gap) for r,value in zip(importance,logs)]
        gram=j@j.T
        ca=np.array([float(sum(Decimal.from_float(float(value))*a for value,a in zip(row,adjustment))) for row in gram])
    if gap>1e-4:
        mask=np.ones(2);rhs=np.zeros(2)
        if (ca>0).any():
            mask[ca>0]=0;rhs=ca.copy();rhs[ca>0]=0
            largest=np.array([value==max(weighted) for value in weighted]);mask[largest]=1;rhs[largest]=0
        a=-mask[:,None]*gram;b=-rhs;c=-ca
    else:
        a=np.vstack([-gram,-ca[None,:]]);b=np.r_[np.zeros(2),-min(ca.max(),0.)];c=-gram.sum(0)
    scales=np.maximum(np.max(np.abs(a),axis=1),np.abs(b));scales=np.where(scales>0,scales,1.)
    reference=linprog(c,A_ub=a/scales[:,None],b_ub=b/scales,A_eq=np.ones((1,2)),b_eq=[1.],bounds=[(0,None)]*2,method='highs')
    assert reference.success
    np.testing.assert_allclose(c@alpha,reference.fun,rtol=0,atol=1e-7)
    assert (a@alpha-b<=1e-7).all() and abs(alpha.sum()-1)<1e-7
    assert core.epo_lp_arr[0].last_move==('bal' if gap>1e-4 else 'dom')


@pytest.mark.parametrize('losses', [[1.2,.7],[1.,1.002]])
def test_pmgda_full_gradient_core_against_independent_direction(losses):
    j=np.array([[2.,0.,5.,0.],[-1.,3.,0.,7.]])
    losses=np.array(losses);ray=np.array([.5,.5])
    core=PMGDACore(4,torch.tensor(ray[None,:],dtype=torch.float64))
    alpha=core.get_alpha(torch.tensor(j),torch.tensor(losses),0).numpy()
    unit_ray=ray/np.linalg.norm(ray);perpendicular=losses-(losses@unit_ray)*unit_ray
    h=np.linalg.norm(perpendicular);derivative=perpendicular/h;gh=derivative@j
    if h>.01:
        gradients=np.vstack([j,gh]);norms=np.linalg.norm(gradients,axis=1)
        units=gradients/norms[:,None]
        products=gradients@units.T
        a=np.c_[-products,[-1.,-1.,0.]];b=np.r_[0.,0.,-.95*norms[-1]]
        reference=linprog([0.,0.,0.,1.],A_ub=a,b_ub=b,
            A_eq=[[1.,1.,1.,0.]],b_eq=[1.],bounds=[(0,None)]*3+[(None,None)],method='highs')
        assert reference.success
        direction=reference.x[:3]@units
        # The optimum can have multiple weights; compare constraints and optimal z.
        actual=alpha@j
        assert np.max(-j@actual)<=reference.fun+1e-7
        assert gh@actual>=.95*norms[-1]-1e-7
        assert np.isfinite(direction).all()
    else:
        tangent=gh/np.linalg.norm(gh)
        projected=j-(j@tangent)[:,None]*tangent
        delta=projected[0]-projected[1]
        weight=np.clip(-(projected[1]@delta)/(delta@delta),0,1) if delta@delta else .5
        reference=weight*projected[0]+(1-weight)*projected[1]
        np.testing.assert_allclose(alpha@j,reference,rtol=1e-7,atol=1e-7)
        assert abs(gh@(alpha@j))<1e-7


def test_signed_coefficients_are_not_clipped_or_renormalized():
    model=torch.nn.Linear(2,1,bias=False)
    proof=apply_full_parameter_direction(model,torch.eye(2),torch.tensor([-2.,3.]))
    torch.testing.assert_close(model.weight.grad,torch.tensor([[-2.,3.]]),rtol=0,atol=0)
    assert proof['transport_normalized_max_error']==0


@pytest.mark.parametrize('method,options', [('ls',{'weights':[.2,.8]}),('epo',{'ray':[.2,.8]}),('pmgda',{'ray':[.2,.8]})])
def test_full_parameter_shared_private_semantics(rows,method,options):
    trainer=MultiMNISTPreferenceTrainer(method,317,batch_size=5,**options)
    reference=copy.deepcopy(trainer.model)
    order=torch.randperm(len(rows),generator=torch.Generator().manual_seed(317))
    output=reference(rows.images[order])
    losses=[F.cross_entropy(output['logits_l'],rows.labels[order,0]),F.cross_entropy(output['logits_r'],rows.labels[order,1])]
    parameters=list(reference.parameters());jac=[]
    for loss in losses:
        values=torch.autograd.grad(loss,parameters,retain_graph=True,allow_unused=True)
        jac.append(torch.cat([torch.zeros_like(parameter).reshape(-1) if value is None else value.reshape(-1)
                              for parameter,value in zip(parameters,values)]))
    jac=torch.stack(jac).detach().double()
    assert jac.shape==(2,31910)
    assert torch.count_nonzero(jac[0,-510:])==0
    assert torch.count_nonzero(jac[1,-1020:-510])==0
    captured={}
    if method!='ls':
        original=trainer.core.get_alpha
        def collect(j,l,index):
            captured['j']=j.clone();captured['losses']=l.clone()
            return original(j,l,index)
        trainer.core.get_alpha=collect
    trainer.train_epoch(rows)
    alpha=torch.tensor(trainer.history[0]['coefficients'],dtype=torch.float64)
    if method=='ls':
        (.2*losses[0]+.8*losses[1]).backward()
        expected=torch.cat([parameter.grad.reshape(-1) for parameter in reference.parameters()])
    else:
        expected=(alpha@jac).float()
    actual=torch.cat([parameter.grad.reshape(-1) for parameter in trainer.model.parameters()])
    torch.testing.assert_close(actual,expected,rtol=2e-6,atol=2e-6)
    if method!='ls':
        torch.testing.assert_close(captured['j'],jac,rtol=0,atol=0)
        assert captured['j'].device.type=='cpu' and captured['j'].dtype==torch.float64
        assert trainer._config()['private_head_rule']=='same_task_coefficient_as_shared'


def test_equal_weight_ls_matches_explicit_mean_loss_update(rows):
    current=MultiMNISTPreferenceTrainer('ls',317,batch_size=5,weights=[.5,.5])
    assert current._config()['core_dtype'] is None
    assert current._config()['transport']=='float32_weighted_loss_backward'
    reference=copy.deepcopy(current.model)
    optimizer=torch.optim.Adam(reference.parameters(),lr=.001)
    order=torch.randperm(len(rows),generator=torch.Generator().manual_seed(317))
    output=reference(rows.images[order])
    loss=.5*(F.cross_entropy(output['logits_l'],rows.labels[order,0])+F.cross_entropy(output['logits_r'],rows.labels[order,1]))
    loss.backward();optimizer.step()
    current.train_epoch(rows)
    same(reference.state_dict(),current.model.state_dict())
    same(optimizer.state_dict(),current.optimizer.state_dict())


@pytest.mark.parametrize('method,options', [('ls',{'weights':[.2,.8]}),('epo',{'ray':[.5,.5]}),('pmgda',{'ray':[.5,.5]})])
def test_complete_epoch_recovery(rows,tmp_path,method,options):
    first=MultiMNISTPreferenceTrainer(method,317,batch_size=2,**options)
    context={'fixture':'five-generated-rows'}
    first.train_epoch(rows)
    checkpoint=first.save_checkpoint(tmp_path/'prefix.pt',context=context)
    restored=MultiMNISTPreferenceTrainer(method,317,batch_size=2,**options)
    restored.load_checkpoint(checkpoint,expected_context=context)
    same(first.state_dict(context=context),restored.state_dict(context=context))
    first.train_epoch(rows);restored.train_epoch(rows)
    same(numerical(first.state_dict(context=context)),numerical(restored.state_dict(context=context)))
    assert first.global_updates==6 and first.completed_epochs==2
    with pytest.raises(FileExistsError):
        first.save_checkpoint(checkpoint,context=context)


def test_data_loader_never_decodes_official_test_and_rejects_overlap(tmp_path,monkeypatch):
    rng=np.random.default_rng(711)
    path=tmp_path/'author.npz'
    np.savez(path,trainX=rng.integers(0,256,(8,36,36),dtype=np.uint8),
             trainLabel=rng.integers(0,10,(8,2),dtype=np.int64),testX=['do not read'],testLabel=['do not read'])
    original=np.lib.npyio.NpzFile.__getitem__
    def guarded(self,key):
        assert key not in ['testX','testLabel']
        return original(self,key)
    monkeypatch.setattr(np.lib.npyio.NpzFile,'__getitem__',guarded)
    train,validation,identity=load_preference_development(path,train_rows=5,validation_rows=2)
    assert len(train)==5 and len(validation)==2 and not identity['official_test_decoded']
    with pytest.raises(ValueError,match='overlap'):
        load_preference_development(path,train_indices=np.array([0,1]),validation_indices=np.array([1,2]))


def test_preference_and_partial_epoch_contract(rows,tmp_path):
    with pytest.raises(ValueError,match='strictly positive'):
        MultiMNISTPreferenceTrainer('epo',317,ray=[1.,0.])
    with pytest.raises(ValueError,match='requires weights'):
        MultiMNISTPreferenceTrainer('ls',317,ray=[.5,.5])
    with pytest.raises(ValueError,match='summing to one'):
        MultiMNISTPreferenceTrainer('ls',317,weights=[1.,3.])
    trainer=MultiMNISTPreferenceTrainer('pmgda',317,batch_size=2,ray=[.5,.5])
    def interrupt(event):
        raise RuntimeError('deliberate partial-epoch test')
    with pytest.raises(RuntimeError,match='deliberate'):
        trainer.train_epoch(rows,on_update=interrupt)
    with pytest.raises(RuntimeError,match='epoch boundary'):
        trainer.save_checkpoint(tmp_path/'invalid.pt')
