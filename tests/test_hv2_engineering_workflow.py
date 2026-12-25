"""Author HV2 tensor contract and recoverable generic two/three-objective entry."""
from pathlib import Path
import numpy as np
import pytest
import torch

from libmoon.solver.psl.hv1_workflow import HV1PSLWorkflow
from libmoon.solver.psl.hv2_workflow import HV2PSLWorkflow,hv2_loss


def equal(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


@pytest.mark.parametrize('n_obj',[2,3])
def test_loss_matches_author_per_vector_max_and_tie_subgradient(n_obj):
    f=torch.tensor([[1.]*n_obj,[2.]*n_obj],dtype=torch.float64,requires_grad=True)
    directions=torch.full_like(f,.5)
    actual=hv2_loss(f,directions,[0.]*n_obj)
    expected=torch.stack([torch.max(v.pow(n_obj)/p.pow(n_obj)) for v,p in zip(f,directions)]).mean()
    assert torch.equal(actual,expected)
    assert torch.equal(torch.autograd.grad(actual,f,retain_graph=True)[0],torch.autograd.grad(expected,f)[0])
    with pytest.raises(ValueError,match='lower bound'):hv2_loss(f,directions,[3.]*n_obj)


@pytest.mark.parametrize('n_obj',[2,3])
def test_generic_model_update_full_state_recovery_and_inference(n_obj,tmp_path):
    class Problem:
        n_var=2;lbound=np.zeros(2);ubound=np.ones(2)
        def evaluate(self,x):
            return torch.stack([(x-(i/(n_obj-1))).square().sum(1)+.1 for i in range(n_obj)],1)
    problem=Problem();problem.n_obj=n_obj
    options=dict(identity='two-three-objective-fixture',ideal=[0.]*n_obj,seed=2,batch_size=8)
    a=HV2PSLWorkflow(problem,**options)
    hv1=HV1PSLWorkflow(problem,identity=options['identity'],reference=[2.]*n_obj,seed=2,batch_size=8)
    assert equal(a.model.state_dict(),hv1.model.state_dict())
    assert torch.equal(a.sample_directions(),hv1.sample_directions())
    first=a.step();assert first['step']==1 and first['objective_vector_evaluations']==8
    path=tmp_path/'state.pt';a.save(path)
    b=HV2PSLWorkflow(problem,**options);b.load(path)
    assert equal(a.state_dict(),b.state_dict())
    assert a.step()==b.step() and equal(a.state_dict(),b.state_dict())
    a.save(path)
    restored=HV2PSLWorkflow(problem,**options).load_for_inference(path)
    inputs=np.full((3,n_obj),1/np.sqrt(n_obj),dtype=np.float32)
    np.testing.assert_array_equal(a.generate(inputs),restored.generate(inputs))
    assert np.all((restored.generate(inputs)>=0)&(restored.generate(inputs)<=1))
    with pytest.raises(RuntimeError,match='Inference'):restored.step()
    wrong=HV2PSLWorkflow(problem,**dict(options,ideal=[-.1]*n_obj))
    with pytest.raises(ValueError,match='contract'):wrong.load(path)
    with pytest.raises(ValueError,match='contract'):wrong.load_for_inference(path)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda_complete_state_and_cpu_inference(tmp_path):
    class Problem:
        n_obj=3;n_var=2;lbound=np.zeros(2);ubound=np.ones(2)
        def evaluate(self,x):
            return torch.stack([x.square().sum(1)+.1,(x-.5).square().sum(1)+.1,(x-1).square().sum(1)+.1],1)
    options=dict(identity='native-CUDA-HV2-recovery',ideal=[0.]*3,seed=2,batch_size=8)
    first=HV2PSLWorkflow(Problem(),device='cuda:0',**options);first.step()
    path=tmp_path/'cuda.pt';first.save(path)
    second=HV2PSLWorkflow(Problem(),device='cuda:0',**options);second.load(path)
    assert equal(first.state_dict(),second.state_dict())
    assert first.step()==second.step() and equal(first.state_dict(),second.state_dict())
    first.save(path)
    cpu=HV2PSLWorkflow(Problem(),device='cpu',**options).load_for_inference(path)
    conditions=np.array([[.2,.3,.9],[.8,.1,.2]],dtype=np.float32)
    np.testing.assert_allclose(first.generate(conditions),cpu.generate(conditions),rtol=1e-5,atol=1e-6)
