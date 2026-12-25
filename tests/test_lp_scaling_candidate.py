"""Default scaling: feasibility, objective equivalence and actual solver paths."""
from pathlib import Path
import numpy as np
import pytest
import torch
from cvxopt import matrix,solvers
from scipy.optimize import linprog
from libmoon.solver.gradient.methods.core.lp_validation import scale_lp,validate_lp_solution
from libmoon.solver.gradient.methods import pmgda_solver as pm
from libmoon.solver.gradient.methods.epo_solver import EPO_LP
from libmoon.solver.gradient.methods.epo_solver import EPOSolver
from libmoon.problem.synthetic.dtlz import DTLZ2

FIXTURES=Path(__file__).parent/'fixtures/r2_lp'
CASES=[FIXTURES/(tag+'-'+device+'.npz') for tag in ('pmgda-412','pmgda-414','epo-415')
       for device in ('cpu','cuda')]


@pytest.mark.parametrize('path',CASES,ids=lambda p:p.stem)
def test_saved_lp_equivalence_to_independent_optimum(path):
    with np.load(path,allow_pickle=False) as data:
        c,a,b,e,t=[data['lp_'+k] for k in ('c','A','b','E','e')]
    cc,aa,bb,ee,tt=scale_lp(c,a,b,e,t)
    result=solvers.lp(*[matrix(v) for v in (cc,aa,bb,ee,tt)],solver='glpk',
                      options={'glpk':{'msg_lev':'GLP_MSG_OFF','tm_lim':5000}})
    assert result['status']=='optimal'
    x=np.asarray(result['x']).ravel()
    validate_lp_solution(x,len(c),a,b,e,t)
    ref=linprog(c,A_ub=a,b_ub=b,A_eq=e,b_eq=t,bounds=[(None,None)]*len(c),
                method='highs',options={'time_limit':5.})
    assert ref.success
    np.testing.assert_allclose(c@x,ref.fun,rtol=2e-6,atol=1e-8)


@pytest.mark.parametrize('path',CASES,ids=lambda p:p.stem)
def test_default_actual_solver_on_saved_state(path):
    with np.load(path,allow_pickle=False) as data:
        j,y,pref=data['J'],data['y'],data['preference']
        c,a,b,e,t=[data['lp_'+k] for k in ('c','A','b','E','e')]
    device='cuda' if path.stem.endswith('cuda') else 'cpu'
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    if path.stem.startswith('pmgda'):
        jt=torch.tensor(j,dtype=torch.float64,device=device)
        loss=torch.tensor(y,dtype=torch.float64,device=device,requires_grad=True)
        pt=torch.tensor(pref,dtype=torch.float64,device=device)
        h=pm.constraint(loss,pt);ch=torch.autograd.grad(h.sum(),loss)[0]
        alpha=pm.solve_pmgda(jt,ch,h.detach().cpu().numpy(),.01,.95)
        direction=(-alpha@jt).detach().cpu().numpy()
        g=(ch@jt).detach().cpu().numpy()
        assert g@direction<=-.95*np.linalg.norm(g)+1e-7
        achieved=np.max(j@direction)
    else:
        solver=EPO_LP(5,14,1/pref)
        alpha=solver.get_alpha(y,j)
        validate_lp_solution(alpha,5,a,b,e,t)
        achieved=c@alpha
        np.testing.assert_allclose(solver.gamma,-achieved,atol=1e-8)
    ref=linprog(c,A_ub=a,b_ub=b,A_eq=e,b_eq=t,bounds=[(None,None)]*len(c),method='highs')
    assert ref.success
    np.testing.assert_allclose(achieved,ref.fun,rtol=2e-6,atol=1e-8)


@pytest.mark.parametrize('seed',range(12))
def test_scaled_random_feasible_programs(seed):
    rng=np.random.default_rng(seed)
    # Simplex with additional inequalities known to contain a uniform witness.
    n=5;a=rng.normal(size=(7,n));b=a@np.full(n,1/n)+rng.uniform(.01,1,7)
    a=np.vstack([a,-np.eye(n)]);b=np.r_[b,np.zeros(n)]
    e=np.ones((1,n));t=np.ones(1);c=rng.normal(size=n)
    factors=10.**rng.uniform(-60,60,len(b))
    cc,aa,bb,ee,tt=scale_lp(c*1e30,a*factors[:,None],b*factors,e*1e-40,t*1e-40)
    result=solvers.lp(*[matrix(v) for v in (cc,aa,bb,ee,tt)],solver='glpk',options={'glpk':{'msg_lev':'GLP_MSG_OFF'}})
    assert result['status']=='optimal'
    x=np.asarray(result['x']).ravel()
    validate_lp_solution(x,n,a,b,e,t)
    ref=linprog(c,A_ub=a,b_ub=b,A_eq=e,b_eq=t,bounds=[(None,None)]*n,method='highs')
    assert ref.success
    np.testing.assert_allclose(c@x,ref.fun,atol=1e-8,rtol=1e-7)


def test_zero_rows_zero_objective_and_underflow():
    c,a,b,e,t=scale_lp(np.zeros(2),np.zeros((1,2)),np.zeros(1),np.ones((1,2)),np.ones(1))
    assert not a.any() and not c.any()
    original = np.array([[1e308,1e-308]])
    _, preserved, bound, _, _ = scale_lp(np.ones(2),original,np.ones(1),e,t)
    np.testing.assert_array_equal(preserved,original)
    np.testing.assert_array_equal(bound,np.ones(1))


@pytest.mark.parametrize('loss,eps,relax',[([1.,2.],1e-4,False),([1.,1.],1e-4,False),([1.,1.],1e-4,True)])
def test_epo_normal_unique_direction_and_gamma_unchanged(loss,eps,relax):
    gram=np.array([[2.,-.5],[-.5,1.]])
    raw=EPO_LP(2,2,np.ones(2),eps=eps,lp_scaling=False)
    scaled=EPO_LP(2,2,np.ones(2),eps=eps,lp_scaling=True)
    a=raw.get_alpha(loss,gram,C=True,relax=relax)
    b=scaled.get_alpha(loss,gram,C=True,relax=relax)
    np.testing.assert_allclose(a,b,atol=1e-7)
    np.testing.assert_allclose(raw.gamma,scaled.gamma,atol=1e-7)


@pytest.mark.parametrize('m',[3,5])
@pytest.mark.parametrize('seed',range(4))
def test_pmgda_normal_correction_optimum_preserved(m,seed):
    rng=np.random.default_rng(100*m+seed)
    j=rng.normal(size=(m,7));ch=rng.normal(size=m);g=ch@j
    gradients=np.vstack([j,g]);unit=gradients/np.linalg.norm(gradients,axis=1)[:,None]
    a=np.vstack([np.c_[-j@unit.T,-np.ones(m)],np.r_[-g@unit.T,0.]])
    b=np.r_[np.zeros(m),-.95*np.linalg.norm(g)]
    ref=linprog(np.r_[np.zeros(m+1),1.],A_ub=a,b_ub=b,A_eq=[np.r_[np.ones(m+1),0.]],
                b_eq=[1.],bounds=[(0,None)]*(m+1)+[(None,None)],method='highs')
    assert ref.success
    jt=torch.tensor(j,dtype=torch.float64)
    for enabled in [False,True]:
        alpha=pm.solve_pmgda(jt,ch,1.,.01,.95,lp_scaling=enabled)
        direction=(-alpha@jt).numpy()
        assert g@direction<=-.95*np.linalg.norm(g)+1e-7
        np.testing.assert_allclose(np.max(j@direction),ref.fun,atol=1e-7,rtol=1e-6)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('enabled', [None, False, True])
@pytest.mark.parametrize('solver_class', [EPOSolver, pm.PMGDASolver])
def test_public_solver_scaling_complete_trajectory(device, enabled, solver_class):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    problem = DTLZ2(n_var=12, n_obj=3)
    prefs = torch.tensor([[.2,.3,.5],[.5,.3,.2]], dtype=torch.float64, device=device)
    options = {} if enabled is None else {'lp_scaling': enabled}
    solver = solver_class(problem, prefs, n_epoch=4, tol=None, **options)
    enabled = True if enabled is None else enabled
    if solver_class is EPOSolver:
        assert all(lp.lp_scaling is enabled for lp in solver.core_solver.epo_lp_arr)
    else:
        assert solver.core_solver.lp_scaling is enabled
    x = torch.tensor(np.random.default_rng(918).uniform(.2,.8,(2,12)),
                     dtype=torch.float64, device=device)
    result = solver.solve(x)
    assert result['n_iter'] == 4 and result['stop_reason'] == 'max_epochs'
    assert np.isfinite(result['x']).all() and np.isfinite(result['y']).all()
    from pymoo.problems import get_problem
    expected = get_problem('dtlz2', n_var=12, n_obj=3).evaluate(result['x'])
    np.testing.assert_allclose(result['y'], expected, rtol=1e-10, atol=1e-12)
