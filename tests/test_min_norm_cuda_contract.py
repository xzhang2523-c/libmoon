"""CUDA inputs to the retained solver, actual gradients and SGD updates."""
import numpy as np
import pytest
import torch

from libmoon.solver.gradient.methods.core.min_norm_solvers_numpy import MinNormSolver

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')


@pytest.mark.parametrize('objectives',[2,3,5])
@pytest.mark.parametrize('algorithm',['find_min_norm_element','find_min_norm_element_FW'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_cuda_coefficients_cost_and_actual_sgd_update(objectives,algorithm,dtype):
    results=[]
    for device in ['cpu','cuda']:
        initial=torch.linspace(-.2,.3,6,dtype=dtype,device=device)
        first=torch.nn.Parameter(initial[:4].clone())
        second=torch.nn.Parameter(initial[4:].clone())
        jacobian=torch.eye(6,dtype=dtype,device=device)[:objectives]
        gradients=[]
        for row in jacobian:
            loss=(row[:4]*first).sum()+(row[4:]*second).sum()
            gradients.append(list(torch.autograd.grad(loss,[first,second])))
        weights,cost=getattr(MinNormSolver,algorithm)(gradients)
        np.testing.assert_allclose(weights,np.full(objectives,1/objectives),rtol=0,atol=4*MinNormSolver.STOP_CRIT)
        optimizer=torch.optim.SGD([first,second],lr=.1)
        for block,parameter in enumerate([first,second]):
            parameter.grad=sum(float(w)*g[block] for w,g in zip(weights,gradients))
            assert parameter.grad.device==parameter.device and parameter.grad.dtype==dtype
        direction=torch.cat([first.grad,second.grad])
        torch.testing.assert_close(direction,torch.as_tensor(weights,dtype=dtype,device=device)@jacobian,rtol=0,atol=1e-7 if dtype==torch.float32 else 1e-15)
        np.testing.assert_allclose(cost,float(direction.double().square().sum()),rtol=1e-6 if dtype==torch.float32 else 1e-12,atol=1e-12)
        optimizer.step()
        actual=torch.cat([first,second]).detach()
        torch.testing.assert_close(actual,initial-.1*direction,rtol=0,atol=1e-7 if dtype==torch.float32 else 1e-15)
        results.append((weights,cost,actual.cpu()))
    np.testing.assert_array_equal(results[0][0],results[1][0])
    assert results[0][1]==results[1][1]
    torch.testing.assert_close(results[0][2],results[1][2],rtol=0,atol=1e-7 if dtype==torch.float32 else 1e-15)


@pytest.mark.parametrize('bad',['nan','inf','empty','shape','overflow'])
def test_bad_cuda_gradient_inputs_never_return_coefficients(bad):
    a=torch.tensor([1.,0.],device='cuda');b=a.clone()
    if bad in ('nan','inf'):b[0]=float(bad)
    elif bad=='empty':a=b=torch.empty(0,device='cuda')
    elif bad=='shape':b=torch.ones(3,device='cuda')
    else:a=b=torch.full((2,),1e30,device='cuda')
    with pytest.raises(ValueError,match='gradient|Gradient'):
        MinNormSolver.find_min_norm_element([[a],[b]])
