import numpy as np
import pytest
import torch
from pymoo.problems import get_problem
import libmoon.problem.synthetic.dtlz as dtlz



@pytest.mark.parametrize('family',[1,3])
@pytest.mark.parametrize('m',[3,5])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('device',['cpu','cuda'])
def test_stable_values_and_independent_finite_difference(family,m,dtype,device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    values=np.random.default_rng(73).uniform(.05,.95,(20,m+9))
    for i,delta in enumerate((0,1e-7,1e-6,1e-5,1e-4,1e-3)):
        values[i,m-1:]=.5+delta
    values[:3,:m-1]=1-1e-5
    values[3:6,:m-1]=1e-5
    x=torch.tensor(values,dtype=dtype,device=device,requires_grad=True)
    rounded=x.detach().cpu().double().numpy()
    oracle=get_problem(f'dtlz{family}',n_var=m+9,n_obj=m)
    model=getattr(dtlz,f'DTLZ{family}')(n_var=m+9,n_obj=m)
    y=model.evaluate(x)
    np.testing.assert_allclose(y.detach().cpu(),oracle.evaluate(rounded),rtol=2e-5,atol=2e-6)
    np.testing.assert_allclose(model.evaluate(x.detach().cpu().numpy()),oracle.evaluate(rounded),rtol=2e-5,atol=2e-6)
    for j in range(m):
        grad=torch.autograd.grad(y[:,j].sum(),x,retain_graph=True)[0].detach().cpu().numpy()
        finite=np.empty_like(rounded)
        for k in range(m+9):
            plus,minus=rounded.copy(),rounded.copy();plus[:,k]+=1e-6;minus[:,k]-=1e-6
            finite[:,k]=(oracle.evaluate(plus)[:,j]-oracle.evaluate(minus)[:,j])/2e-6
        np.testing.assert_allclose(grad,finite,rtol=5e-4,atol=.003)
