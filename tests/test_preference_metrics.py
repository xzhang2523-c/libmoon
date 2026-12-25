import json
import numpy as np
import pytest
import torch
from libmoon.metrics import preference_ray_report


def test_geometry_and_balance_have_independent_closed_form_references():
    report=preference_ray_report([[3.,1.],[2.,2.]],[[1.,1.],[1.,1.]])
    assert report['angle_degrees'][0]==pytest.approx(np.degrees(np.arctan(.5)))
    assert report['perpendicular_distance'][0]==pytest.approx(np.sqrt(2))
    assert report['relative_perpendicular_distance'][0]==pytest.approx(1/np.sqrt(5))
    assert report['epo_imbalance'][0]==pytest.approx(.75*np.log(1.5)+.25*np.log(.5))
    assert report['angle_degrees'][1]<1e-12
    assert report['epo_within_tolerance']==[False,True]
    json.dumps(report,allow_nan=False)


def test_row_assignments_matter_even_when_set_metrics_are_identical():
    f=np.array([[1.,3.],[3.,1.]])
    correct=preference_ray_report(f,f)
    swapped=preference_ray_report(f,f[::-1])
    assert correct['summary']['max_angle_degrees']<1e-12
    assert swapped['summary']['mean_angle_degrees']>50


def test_ray_scale_invariance_and_objective_scale_dependence():
    f=np.array([[3.,1.],[2.,4.]])
    p=np.array([[1.,1.],[1.,3.]])
    a=preference_ray_report(f,p)
    b=preference_ray_report(f*100,p*np.array([[1e200],[1e-200]]))
    np.testing.assert_allclose(a['angle_degrees'],b['angle_degrees'],rtol=1e-12)
    np.testing.assert_allclose(a['epo_imbalance'],b['epo_imbalance'],atol=1e-13)
    np.testing.assert_allclose(np.array(a['perpendicular_distance'])*100,b['perpendicular_distance'])


def test_zero_component_has_finite_imbalance_but_is_outside_epo_domain():
    report=preference_ray_report([[0.,1.]],[[1.,1.]],epo_tol=1.)
    assert report['angle_degrees']==pytest.approx([45.])
    assert report['epo_imbalance']==pytest.approx([np.log(2)])
    assert report['epo_positive_domain']==[False]
    assert report['epo_within_tolerance']==[False]


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable'))])
def test_tensor_inputs_and_current_solver_residuals(device):
    from libmoon.solver.gradient.methods.epo_solver import adjustments
    from libmoon.solver.gradient.methods.pmgda_solver import constraint
    f=torch.tensor([[.7,1.2],[1.3,.3]],device=device,dtype=torch.float64,requires_grad=True)
    p=torch.tensor([[.3,.7],[.8,.2]],device=device,dtype=torch.float64)
    report=preference_ray_report(f,p)
    for i in range(len(f)):
        assert report['perpendicular_distance'][i]==pytest.approx(float(constraint(f[i],p[i]).detach()),abs=1e-12)
        _,mu,_=adjustments(f[i],1/p[i])
        assert report['epo_imbalance'][i]==pytest.approx(mu,abs=1e-12)
    assert f.grad is None


@pytest.mark.parametrize('f,p', [([[0,0]],[[1,1]]),([[-1,2]],[[1,1]]),([[1,2]],[[0,1]]),
                                 ([[1,2]],[[1,2],[2,1]]),([[np.nan,1]],[[1,1]])])
def test_undefined_geometry_is_not_silently_scored(f,p):
    with pytest.raises(ValueError): preference_ray_report(f,p)
