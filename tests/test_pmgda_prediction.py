import numpy as np
import pytest
import torch
from scipy.optimize import minimize, linprog

from libmoon.solver.gradient.methods import pmgda_solver as pm

candidate = pm
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_review_counterexample(device,dtype):
    pref=torch.tensor([.8,.2],dtype=dtype,device=device)
    loss=torch.tensor([.8012126781251817,.19514928749927335],dtype=dtype,device=device,requires_grad=True)
    h=pm.constraint(loss,pref)
    c=torch.autograd.grad(h.sum(),loss)[0]
    j=torch.diag(torch.tensor([2.,1.],dtype=dtype,device=device))
    from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda
    old=-solve_mgda(j)@j
    direction=-candidate.prediction_coefficients(j,c)@j
    assert abs(float((c@j)@old))>.5
    assert abs(float((c@j)@direction))<2e-6
    assert torch.all(j@direction<0)
    assert float(pm.constraint(loss.detach()+1e-4*(j@direction),pref))<=float(h.detach())+2e-7


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('m',[2,3,5])
@pytest.mark.parametrize('seed',range(8))
def test_prediction_against_independent_primal_qp(device,dtype,m,seed):
    rng=np.random.default_rng(seed+10*m)
    j=rng.normal(size=(m,7));c=rng.normal(size=m)
    if dtype==torch.float32:
        j=j.astype(np.float32).astype(np.float64);c=c.astype(np.float32).astype(np.float64)
    g=c@j
    # Independent optimization in decision space: min t+||d||^2/2,
    # Jd <= t and g.d=0, not the candidate's projected-simplex construction.
    constraints=[{'type':'ineq','fun':lambda v:v[-1]-j@v[:-1],
                  'jac':lambda v:np.c_[-j,np.ones(m)]},
                 {'type':'eq','fun':lambda v:g@v[:-1],
                  'jac':lambda v:np.r_[g,0.]}]
    ref=minimize(lambda v:v[-1]+.5*(v[:-1]@v[:-1]),np.zeros(8),
                 jac=lambda v:np.r_[v[:-1],1.],constraints=constraints,
                 method='SLSQP',options={'ftol':1e-12,'maxiter':1000})
    assert ref.success,ref.message
    jt=torch.tensor(j,device=device,dtype=dtype)
    d=(-candidate.prediction_coefficients(jt,c)@jt).cpu().numpy()
    np.testing.assert_allclose(d,ref.x[:-1],atol=1e-5,rtol=1e-5)
    assert abs(g@d)<(2e-5 if dtype==torch.float32 else 1e-8)
    assert np.max(j@d)<=(2e-5 if dtype==torch.float32 else 1e-7)


@pytest.mark.parametrize('scale',[1e-12,1.,1e12])
@pytest.mark.parametrize('kind',['zero_constraint','duplicate','opposite','zero_jacobian'])
def test_degenerate_and_scaled_inputs(scale,kind):
    j=np.array([[1.,2.],[1.,2.],[1.,2.]])
    c=np.array([.2,-.1,.3])
    if kind=='zero_constraint':c[:]=0
    if kind=='opposite':j[1]=-j[0]
    if kind=='zero_jacobian':j[:]=0
    jt=torch.tensor(j*scale,dtype=torch.float64)
    a=candidate.prediction_coefficients(jt,c)
    d=(-a@jt).numpy()/scale
    assert np.isfinite(d).all()
    if kind=='zero_constraint':np.testing.assert_allclose(d,-j[0],atol=1e-7)
    else:np.testing.assert_allclose(d,0,atol=1e-7)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('seed',range(8))
def test_existing_correction_against_independent_lp(device,dtype,seed):
    rng=np.random.default_rng(seed)
    j=rng.normal(size=(3,5));c=rng.normal(size=3)
    if dtype==torch.float32:
        j=j.astype(np.float32).astype(np.float64);c=c.astype(np.float32).astype(np.float64)
    g=c@j
    gradients=np.vstack([j,g]);norms=np.linalg.norm(gradients,axis=1)
    unit=gradients/norms[:,None]
    # Build primal inequalities from directional derivatives of each unit row.
    a=np.vstack([np.c_[-j@unit.T,-np.ones(3)],np.r_[-g@unit.T,0.]])
    b=np.r_[np.zeros(3),-.95*np.linalg.norm(g)]
    ref=linprog([0,0,0,0,1],A_ub=a,b_ub=b,A_eq=[[1,1,1,1,0]],b_eq=[1],
                bounds=[(0,None)]*4+[(None,None)],method='highs')
    assert ref.success
    jt=torch.tensor(j,device=device,dtype=dtype)
    direction=(-pm.solve_pmgda(jt,c,1.,.01,.95)@jt).cpu().numpy()
    tolerance=2e-6 if dtype==torch.float32 else 1e-7
    assert g@direction<=-.95*np.linalg.norm(g)+tolerance
    assert np.linalg.norm(direction)<=1+tolerance
    np.testing.assert_allclose(np.max(j@direction),ref.fun,rtol=1e-6,atol=tolerance)
