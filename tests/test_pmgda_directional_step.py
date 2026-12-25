import numpy as np
import torch
from libmoon.problem.synthetic.property_cases import CommonQuadratic
from libmoon.solver.gradient.methods.pmgda_solver import PMGDASolver, constraint


def test_adam_can_reverse_valid_correction_but_directional_step_does_not():
    # Frozen first-reversal state from the known-reachable balanced-ray case.
    p=CommonQuadratic(3)
    x=torch.tensor([[-.027515537344422577,.14675247235968775,-.23488845001136438]],dtype=torch.float64)
    pref=torch.ones(1,3,dtype=torch.float64)/3
    h0=float(constraint(p.evaluate(x)[0],pref[0]))
    result=PMGDASolver(p,pref,step_size=.03,n_epoch=1,tol=None,record_history=False,
                      hv_ref=np.ones(3)*1000).solve(x)
    assert result['final_preference_distance'][0]<h0
    assert result['update_rule']=='pmgda_directional_backtracking.v2'
    np.testing.assert_array_equal(x.numpy(),[[-.027515537344422577,.14675247235968775,-.23488845001136438]])


def test_prediction_stays_inside_original_band_and_descends():
    p=CommonQuadratic(3);pref=torch.ones(1,3,dtype=torch.float64)/3
    x=torch.tensor([[-.1619121974811545,.27000063508887434,-.31808716742991416]],dtype=torch.float64)
    before=p.evaluate(x).numpy()
    result=PMGDASolver(p,pref,step_size=.03,n_epoch=4,tol=None,record_history=False,
                      hv_ref=np.ones(3)*1000).solve(x)
    assert result['preference_satisfied']==[True]
    assert (result['y']<=before+1e-12).all()
    assert result['n_iter']==4


def test_legacy_adam_remains_explicit_and_zero_budget_is_valid():
    p=CommonQuadratic(2);pref=torch.ones(1,2,dtype=torch.float64)/2
    x=torch.tensor([[.2,.4]],dtype=torch.float64)
    for rule in ('legacy_adam','directional_backtracking'):
        r=PMGDASolver(p,pref,n_epoch=0,record_history=False,hv_ref=np.ones(2)*1000,update_rule=rule).solve(x)
        assert r['n_iter']==0
        np.testing.assert_array_equal(r['x'],x.numpy())
