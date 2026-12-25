"""Primal QP references and finite-step counterexamples for dominance refinement."""
import numpy as np
import pytest
import torch
from scipy.optimize import minimize
from libmoon.problem.synthetic.zdt import ZDT1
from libmoon.solver.gradient.methods import DominanceRefiner
from libmoon.solver.gradient.methods.dominance_refiner import dominance_directions

DEVICES=['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable'))]


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_dominance_directions_against_primal_qp(device,dtype):
    rng=np.random.default_rng(91)
    j=rng.normal(size=(10,2,4)); x=rng.uniform(-1,1,size=(10,4))
    x[:3,0]=-1; x[3:6,1]=1
    j[0]=0; j[1,1]=j[1,0]; j[2,1]=-j[2,0]
    jac=torch.tensor(j,dtype=dtype,device=device); points=torch.tensor(x,dtype=dtype,device=device)
    directions,lams,gaps=dominance_directions(jac,points,[-1]*4,[1]*4)
    assert directions.dtype==dtype and directions.device==jac.device
    assert torch.all(lams>=0)
    for idx,(row,point) in enumerate(zip(jac.cpu().double().numpy(),points.cpu().double().numpy())):
        for target in range(2):
            g,h=row[target],row[1-target]
            reference=minimize(lambda d:.5*d@d+g@d,np.zeros(4),jac=lambda d:d+g,
                bounds=list(zip(-1-point,1-point)),method='SLSQP',
                constraints=[dict(type='ineq',fun=lambda d:-h@d,jac=lambda d:-h)],
                options=dict(ftol=1e-12,maxiter=1000))
            assert reference.success,reference.message
            d=directions[idx,target].cpu().double().numpy()
            np.testing.assert_allclose(d,reference.x,rtol=1e-5,atol=2e-6)
            assert h@d<=2e-6
            assert .5*d@d+g@d==pytest.approx(reference.fun,abs=2e-6)
    assert float(gaps.max())<(2e-6 if dtype==torch.float32 else 1e-12)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_dominated_zdt_boundary_is_refined_without_moving_front_point(device,dtype):
    problem=ZDT1(n_var=4)
    x=torch.tensor([[1e-5,.5,.5,.5],[.4,1e-5,1e-5,1e-5]],dtype=dtype,device=device)
    original=x.clone()
    result=DominanceRefiner(problem,n_epoch=10).solve(x)
    torch.testing.assert_close(x,original)
    np.testing.assert_array_equal(result['x'][1],original[1].cpu().numpy())
    np.testing.assert_allclose(result['x'][0],np.full(4,1e-5),rtol=0,
                               atol=max(1e-12,torch.finfo(dtype).eps))
    np.testing.assert_array_equal(result['y'][:,0],problem.evaluate(x)[:,0].cpu().numpy())
    assert result['y'][0,1]<float(problem.evaluate(x)[0,1])
    assert np.all(np.diff(result['y_history'],axis=0)<=0)
    assert result['particle_status']==['linear_direction_tolerance']*2


class Curved:
    n_obj=2; n_var=1; lbound=np.array([-2.]); ubound=np.array([2.])
    def evaluate(self,x): return torch.cat((x.square(),(x-1).square()),dim=1)


@pytest.mark.parametrize('device',DEVICES)
def test_curvature_rejects_linearized_improvement_and_reports_blocked(device):
    result=DominanceRefiner(Curved(),bound_margin=0,max_backtracks=6).solve(
        torch.tensor([[0.]],device=device,dtype=torch.float64))
    assert result['n_iter']==0 and result['stop_reason']=='no_accepted_improvement'
    assert result['particle_status']==['line_search_blocked']
    assert result['terminal_trial_counts'].tolist()==[[0,7]]
    assert result['final_direction_norm'][0,1]>1
    np.testing.assert_array_equal(result['x'],[[0.]])
    assert result['objective_batches']==9


@pytest.mark.parametrize('device',DEVICES)
def test_accepted_steps_have_true_dominance_and_target_armijo(device):
    x=torch.tensor([[.2,.8,.6],[.8,.2,.5]],device=device,dtype=torch.float64)
    problem=ZDT1(n_var=3)
    result=DominanceRefiner(problem,n_epoch=8).solve(x)
    before,after=result['y_history'][:-1],result['y_history'][1:]
    assert len(before)>0 and np.all(after<=before)
    for k in range(result['n_iter']):
        for p,target in enumerate(result['targets'][k]):
            if target<0:
                np.testing.assert_array_equal(after[k,p],before[k,p]); continue
            assert after[k,p,target]<before[k,p,target]
            rhs=before[k,p,target]+1e-4*result['step_sizes'][k,p]*result['slopes'][k,p,target]
            assert after[k,p,target]<=rhs
    np.testing.assert_allclose(result['y'],problem.evaluate(result['x']),atol=1e-12)
    assert np.all(result['x_history']>=1e-5) and np.all(result['x_history']<=1-1e-5)


def test_improvement_floor_prevents_roundoff_from_counting_as_success():
    result=DominanceRefiner(ZDT1(n_var=3),improvement_tol=100,max_backtracks=2).solve(
        torch.tensor([[1e-5,.5,.5]],dtype=torch.float64))
    assert result['n_iter']==0 and result['particle_status']==['line_search_blocked']


@pytest.mark.parametrize('device',DEVICES)
def test_near_endpoint_front_stops_after_refinement_without_unrelated_qp_failure(device):
    # A saved development run reached this well-conditioned feasible point for
    # the halfspace QP, despite cancellation in the separate MGDA certificate.
    x=torch.full((1,10),1e-5,dtype=torch.float64,device=device)
    x[:,0]=2.1137564933705286e-5
    result=DominanceRefiner(ZDT1(n_var=10)).solve(x)
    assert result['n_iter']==0
    np.testing.assert_array_equal(result['x'],x.cpu().numpy())
    assert result['particle_status']==['linear_direction_tolerance']


@pytest.mark.parametrize('kwargs',[{'step_size':0},{'direction_tol':0},{'improvement_tol':-1},
                                   {'max_backtracks':-1},{'n_epoch':0},{'bound_margin':float('nan')}])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError): DominanceRefiner(Curved(),**kwargs)


def test_invalid_domain_and_objective_count():
    class Three(Curved): n_obj=3
    with pytest.raises(ValueError): DominanceRefiner(Three())
    with pytest.raises(ValueError,match='feasible'):
        DominanceRefiner(Curved()).solve(torch.tensor([[3.]]))
