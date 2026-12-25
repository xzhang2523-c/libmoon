import numpy as np
import pytest
import torch
from scripts.evaluation_costs import CostAudit, run_nsga2
from scripts.benchmark_vlmop1 import make_gradient, seed_everything
from libmoon.util.problems import get_problem


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('method',['ls','tche','mgdaub','epo','pmgda'])
def test_measured_costs_preserve_actual_solver(method,device,tmp_path):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    seed_everything(71)
    problem=get_problem('ZDT1',n_var=10)
    x=torch.tensor(np.random.default_rng(71).uniform(.05,.95,(4,10)),dtype=torch.float64,device=device)
    p=torch.linspace(.05,.95,4,dtype=torch.float64,device=device)
    prefs=torch.stack([p,1-p],dim=1)
    config=dict(steps=3,gradient_lr=.01)
    def solver():
        value=make_gradient('grad_'+method,problem,prefs,config,tmp_path)
        value.history_timing='pre_update'
        return value
    old_grad=torch.autograd.grad;old_backward=torch.autograd.backward
    plain=solver().solve(x)
    tracked=solver()
    with CostAudit(problem,16) as audit:
        actual=tracked.solve(x)
    assert torch.autograd.grad is old_grad and torch.autograd.backward is old_backward
    np.testing.assert_array_equal(plain['x'],actual['x'])
    np.testing.assert_array_equal(plain['y_history'],actual['y_history'])
    counts=audit.summary()
    assert counts['objective_points']==16 and counts['objective_batches']==4
    assert counts['gradient_enabled_points']==12 and counts['no_grad_points']==4
    # Scalarization backpropagates once per update. The other methods apply
    # their already-computed per-point Jacobian directly, without a second
    # backward pass; retain the measured VJP and LP checks below.
    assert counts['autograd_backward_calls']==(3 if method in ['ls','tche'] else 0)
    assert counts['jacobian_batches']==(0 if method in ['ls','tche'] else 3)
    expected_vjp=0 if method in ['ls','tche'] else 24+(12 if method=='pmgda' else 0)
    assert counts['autograd_vjp_calls']==expected_vjp
    if method=='epo':assert counts['solver_requests']==counts['glpk_backend_calls']==12
    elif method=='pmgda':assert counts['solver_requests']==tracked.core_solver.diagnostics['lp_calls']
    else:assert counts['solver_requests']==0


def test_budget_enforcement_and_restoration():
    problem=get_problem('ZDT1',n_var=10)
    original=torch.autograd.grad
    with pytest.raises(RuntimeError,match='budget'):
        with CostAudit(problem,3) as audit:
            problem.evaluate(np.ones((4,10))*.5)
    assert audit.points==0 and torch.autograd.grad is original


@pytest.mark.parametrize('budget',[16,17])
def test_nsga_exact_budget_full_population_and_initialization(budget):
    problem=get_problem('ZDT1',n_var=10)
    initial=np.random.default_rng(71).uniform(.05,.95,(4,10))
    with CostAudit(problem,budget) as audit:
        result=run_nsga2(problem,initial,71,budget)
    assert audit.points==result['n_eval']==budget
    np.testing.assert_array_equal(audit.evaluations[0]['x'],initial)
    assert result['x'].shape==(4,10)
    np.testing.assert_allclose(result['y'],problem.evaluate(result['x']))
    assert audit.summary()['autograd_vjp_calls']==audit.summary()['autograd_backward_calls']==0
