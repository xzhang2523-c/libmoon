"""Independent constrained-QP and nonlinear descent checks."""
import numpy as np
import pytest
import torch
from scipy.optimize import minimize

from libmoon.solver.gradient.methods import BoxMGDASolver
from libmoon.solver.gradient.methods.box_mgda_solver import box_mgda_direction
from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda
from libmoon.problem.synthetic.zdt import ZDT1

DEVICES = ['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable'))]


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_box_direction_matches_independent_primal_qp(device,dtype):
    rng=np.random.default_rng(271)
    j=rng.normal(size=(12,2,4))
    x=rng.uniform(-1,1,size=(12,4))
    x[:4,0]=-1; x[4:8,1]=1
    j[0]=0; j[1,1]=j[1,0]; j[2,1]=-j[2,0]
    jac=torch.tensor(j,dtype=dtype,device=device)
    decisions=torch.tensor(x,dtype=dtype,device=device)
    d,alpha,gap=box_mgda_direction(jac,decisions,[-1]*4,[1]*4)
    assert d.dtype==dtype and d.device==jac.device
    assert torch.all(alpha>=0) and torch.all(alpha<=1)
    torch.testing.assert_close(alpha.sum(1),torch.ones(12,dtype=dtype,device=device))
    # SLSQP solves the primal in d,t, independently of the scalar dual code.
    for row,point,direction in zip(jac.cpu().double().numpy(),decisions.cpu().double().numpy(),d.cpu().double().numpy()):
        a=np.column_stack((-row,np.ones(2)))
        result=minimize(lambda z:.5*z[:-1]@z[:-1]+z[-1],np.zeros(5),
            jac=lambda z:np.r_[z[:-1],1.],method='SLSQP',
            bounds=list(zip(-1-point,1-point))+[(None,None)],
            constraints=[dict(type='ineq',fun=lambda z:a@z,jac=lambda z:a)],
            options=dict(ftol=1e-12,maxiter=1000))
        assert result.success,result.message
        np.testing.assert_allclose(direction,result.x[:-1],atol=2e-6,rtol=2e-5)
        assert np.max(row@direction)+.5*(direction@direction)==pytest.approx(result.fun,abs=2e-6)
    assert float(gap.max()) < (2e-6 if dtype==torch.float32 else 1e-12)


def test_interior_direction_reduces_to_unconstrained_mgda():
    jac=torch.tensor([[[2.,0.],[0.,1.]]],dtype=torch.float64)
    x=torch.zeros(1,2,dtype=torch.float64)
    d,a,_=box_mgda_direction(jac,x,[-10,-10],[10,10])
    expected=solve_mgda(jac[0])
    torch.testing.assert_close(a[0],expected)
    torch.testing.assert_close(d[0],-expected@jac[0])


@pytest.mark.parametrize('device',DEVICES)
def test_zdt_box_front_is_stationary_but_clipped_unconstrained_direction_is_not(device):
    problem=ZDT1(n_var=4)
    x=torch.full((3,4),1e-5,device=device,dtype=torch.float64)
    x[:,0]=torch.tensor([.1,.5,.9],device=device)
    original=x.clone()
    result=BoxMGDASolver(problem,n_epoch=5).solve(x)
    assert result['n_iter']==0 and result['stop_reason']=='stationarity_tolerance'
    np.testing.assert_array_equal(result['x'],original.cpu().numpy())
    torch.testing.assert_close(x,original)
    assert np.max(result['stationarity_norm'])<1e-10
    var=x.detach().requires_grad_(True); y=problem.evaluate(var)
    jac=torch.stack([torch.autograd.grad(y[:,i].sum(),var,retain_graph=True)[0] for i in range(2)],dim=1)
    gradient=torch.stack([solve_mgda(row)@row for row in jac])
    clipped=(x-.01*gradient).clamp(1e-5,1-1e-5)
    assert bool((problem.evaluate(clipped)[:,1]>y[:,1]).all())


class Quadratic:
    n_var=1; n_obj=2
    lbound=np.array([-2.]); ubound=np.array([2.])

    def evaluate(self,x):
        return torch.cat((x.square(),2*x.square()),dim=1)


@pytest.mark.parametrize('device',DEVICES)
def test_armijo_backtracks_and_freezes_stationary_particles(device):
    x=torch.tensor([[.8],[0.]],dtype=torch.float64,device=device)
    result=BoxMGDASolver(Quadratic(),n_epoch=5,bound_margin=0).solve(x)
    assert result['n_iter']==1
    assert result['line_search_trials'][0].tolist()==[2,0]
    np.testing.assert_allclose(result['step_sizes'][0],[.5,0])
    np.testing.assert_array_equal(result['x'],np.zeros((2,1)))
    assert result['stop_reason']=='stationarity_tolerance'
    assert result['objective_batches']==5
    assert result['point_evaluations']==10


def test_line_search_failure_is_explicit():
    with pytest.raises(RuntimeError,match='line search exhausted'):
        BoxMGDASolver(Quadratic(),max_backtracks=0).solve(torch.tensor([[.8]],dtype=torch.float64))


def test_weak_stationarity_does_not_imply_nondominance():
    # At the minimum of f1 no feasible direction strictly decreases BOTH losses.
    # A stationary result may still admit improvement of f2 while f1 stays equal.
    problem=ZDT1(n_var=3)
    x=torch.tensor([[1e-5,.5,.5]],dtype=torch.float64)
    result=BoxMGDASolver(problem).solve(x)
    assert result['n_iter']==0 and result['stop_reason']=='stationarity_tolerance'
    better=problem.evaluate(torch.full_like(x,1e-5)).numpy()
    assert better[0,0]==result['y'][0,0] and better[0,1]<result['y'][0,1]


@pytest.mark.parametrize('device',DEVICES)
def test_near_endpoint_cancellation_compares_feasible_zero_candidate(device):
    x=torch.full((1,10),1e-5,dtype=torch.float64,device=device)
    x[:,0]=2.1137564933705286e-5
    result=BoxMGDASolver(ZDT1(n_var=10)).solve(x)
    assert result['n_iter']==0 and result['stop_reason']=='stationarity_tolerance'
    np.testing.assert_array_equal(result['x'],x.cpu().numpy())
    assert result['final_dual_gap'].max()<1e-12


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_zdt_accepted_steps_are_feasible_monotone_and_satisfy_armijo(device,dtype):
    problem=ZDT1(n_var=4)
    x=torch.tensor([[.2,.4,.6,.8],[.8,.3,.2,.1]],dtype=dtype,device=device)
    result=BoxMGDASolver(problem,n_epoch=12).solve(x)
    xs,ys=result['x_history'],result['y_history']
    atol=1e-12 if dtype==torch.float64 else 2e-6
    assert result['n_iter']>0 and np.all(xs>=1e-5) and np.all(xs<=1-1e-5)
    assert np.all(np.diff(ys,axis=0)<=0)
    np.testing.assert_allclose(ys[1:],np.asarray([problem.evaluate(v) for v in xs[1:]]),atol=atol)
    assert np.all(ys[1:]<=ys[:-1]+1e-4*result['step_sizes'][:,:,None]*result['directional_derivatives']+1e-14)
    # Only floating-point roundoff may require the final feasibility clamp.
    proposal=xs[:-1]+result['step_sizes'][:,:,None]*result['directions']
    np.testing.assert_allclose(xs[1:],proposal,rtol=0,atol=4*np.finfo(xs.dtype).eps)
    np.testing.assert_array_equal(xs[1:],np.clip(proposal,1e-5,1-1e-5))
    np.testing.assert_allclose(result['y'],problem.evaluate(result['x']),atol=atol)


@pytest.mark.parametrize('kwargs',[{'step_size':0},{'step_size':1.1},{'stationarity_tol':0},
                                   {'bound_margin':-1},{'armijo':1},{'backtrack':0},{'max_backtracks':-1}])
def test_invalid_solver_settings(kwargs):
    with pytest.raises(ValueError): BoxMGDASolver(Quadratic(),**kwargs)


def test_domain_and_objective_count_are_explicit():
    class Three(Quadratic): n_obj=3
    with pytest.raises(ValueError,match='two objectives'): BoxMGDASolver(Three())
    with pytest.raises(ValueError,match='feasible'): BoxMGDASolver(Quadratic()).solve(torch.tensor([[3.]]))
    with pytest.raises(ValueError,match='feasible'): BoxMGDASolver(Quadratic(),bound_margin=3).solve(torch.tensor([[0.]]))
    with pytest.raises(ValueError,match='finite'):
        box_mgda_direction(torch.full((1,2,1),float('nan')),torch.zeros(1,1),[-1],[1])
