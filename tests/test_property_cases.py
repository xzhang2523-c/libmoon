import json
import numpy as np
import pytest
import torch
from libmoon.problem.synthetic.property_cases import make_property_case


@pytest.mark.parametrize('case', ['vlmop2','convex2','convex3','pl_candidate','quasiconvex'])
def test_numpy_torch_and_gradients(case):
    p=make_property_case(case)
    x=np.random.default_rng(12).uniform(-.4,.4,(4,p.n_var))
    t=torch.tensor(x,dtype=torch.float64,requires_grad=True)
    y=p.evaluate(t)
    np.testing.assert_allclose(y.detach().numpy(),p.evaluate(x),rtol=1e-12,atol=1e-12)
    assert torch.isfinite(torch.autograd.grad(y.sum(),t)[0]).all()


@pytest.mark.parametrize('case', ['convex2','convex3','pl_candidate'])
def test_scalarization_reference(case):
    p=make_property_case(case);w=np.arange(1,p.n_obj+1,dtype=float);w/=w.sum()
    x=torch.tensor(p.scalarization_reference(w)[None],requires_grad=True)
    grad=torch.autograd.grad((p.evaluate(x)*torch.tensor(w)).sum(),x)[0]
    assert float(grad.abs().max()) < 1e-12
    assert float(p.reference_residual(x.detach().numpy(),w)[0]) < 1e-12
    if case=='pl_candidate':
        # Flat directions give multiple minimizers, while PL has mu=2.
        alternate=x.detach().numpy()+np.array([[1,0,-1,1.]])
        np.testing.assert_allclose(p.evaluate(alternate),p.evaluate(x.detach().numpy()),atol=1e-12)
        assert p.pl_constant==2


def test_quasiconvex_level_sets_and_nonconvex_witness():
    p=make_property_case('quasiconvex')
    x=torch.tensor(p.centers[0]+np.array([2.,0]),requires_grad=True)
    h=torch.autograd.functional.hessian(lambda z:p.evaluate(z[None])[0,0],x)
    assert h[0,0]<0  # Strictly negative second derivative inside the box.
    a=np.array([[-2.,.7]]);b=np.array([[1.,-.4]])
    assert np.all(p.evaluate(.3*a+.7*b)<=np.maximum(p.evaluate(a),p.evaluate(b)))
    with pytest.raises(ValueError,match='does not preserve'):
        p.scalarization_reference([.5,.5])


def test_public_mgda_workflow_preserves_preference_semantics(tmp_path):
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'examples/property_preference_workflow.py'
    spec=importlib.util.spec_from_file_location('property_workflow',path)
    workflow=importlib.util.module_from_spec(spec);spec.loader.exec_module(workflow)
    for case in ('convex2','convex3'):
        report=workflow.run_workflow(tmp_path/(case+'.npz'),case=case,method='mgda',epochs=4,grid='expanded')
        assert report['preference_meaning']=='unused_initialization_labels'
        assert report['iterations']==4 and 'ray_diagnostics' not in report
        assert len(report['minimum_norm_convex_gradient'])==report['trajectories']
        assert np.isfinite(report['minimum_norm_convex_gradient']).all()


@pytest.fixture
def property_workflow():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'examples/property_preference_workflow.py'
    spec=importlib.util.spec_from_file_location('property_workflow_witness',path)
    workflow=importlib.util.module_from_spec(spec);spec.loader.exec_module(workflow)
    return workflow


@pytest.mark.parametrize('case', ['vlmop2','convex2','convex3','pl_candidate','quasiconvex'])
def test_target_rays_have_analytic_pareto_witnesses(case, property_workflow):
    from libmoon.problem.synthetic.property_cases import CommonQuadratic
    problem=make_property_case(case)
    rays,points,values=property_workflow.pareto_ray_grid(problem,case)
    assert len(points)==(7 if problem.n_obj==3 else 5)
    assert np.all(points>=problem.lbound) and np.all(points<=problem.ubound)
    assert np.all(values>0)
    np.testing.assert_allclose(values,problem.evaluate(points),rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(rays,values/values.sum(axis=1,keepdims=True),rtol=1e-12,atol=1e-12)
    if case=='vlmop2':
        # Interior of the Pareto segment between the two objective centers.
        np.testing.assert_allclose(points[:,0],points[:,1],atol=1e-12)
        assert np.max(np.abs(points))<1/np.sqrt(problem.n_var)
    else:
        weights=np.asarray(property_workflow.preference_grid(problem.n_obj,'expanded'))
        x=torch.tensor(points,dtype=torch.float64,requires_grad=True)
        objectives=(CommonQuadratic._evaluate_torch(problem,x) if case=='quasiconvex'
                    else problem.evaluate(x))
        grad=torch.autograd.grad((objectives*torch.tensor(weights)).sum(),x)[0]
        assert float(grad.abs().max())<1e-12


@pytest.mark.parametrize('method', ['epo','pmgda'])
def test_reachable_ray_workflow_saves_and_checks_witnesses(method, property_workflow, tmp_path):
    path=tmp_path/(method+'.npz')
    report=property_workflow.run_workflow(path,case='convex2',method=method,epochs=2,grid='pareto')
    assert report['trajectories']==5 and report['iterations']==2
    assert report['target_witnesses']=='analytic_pareto_decisions_and_objective_values_recomputed'
    with np.load(path,allow_pickle=False) as saved:
        copied={key:saved[key].copy() for key in saved.files}
    if method == 'pmgda':
        assert json.loads(str(copied['metadata_json']))['update_rule'] == 'pmgda_directional_backtracking.v2'
    copied['witness_y'][0,0]+=1
    damaged=tmp_path/'damaged.npz';np.savez_compressed(damaged,**copied)
    with pytest.raises(AssertionError):
        property_workflow.verify_result(damaged)
    # A self-consistent point outside the known Pareto construction is not a witness.
    with np.load(path,allow_pickle=False) as saved:
        copied={key:saved[key].copy() for key in saved.files}
    copied['witness_x'][0,1]+=.1
    copied['witness_y']=make_property_case('convex2').evaluate(copied['witness_x'])
    copied['prefs']=copied['witness_y']/copied['witness_y'].sum(axis=1,keepdims=True)
    np.savez_compressed(damaged,**copied)
    with pytest.raises(AssertionError):
        property_workflow.verify_result(damaged)


def test_pareto_ray_grid_rejects_non_ray_methods(property_workflow,tmp_path):
    for method in ('ls','mgda'):
        with pytest.raises(ValueError,match='EPO/PMGDA target-ray'):
            property_workflow.run_workflow(tmp_path/(method+'.npz'),method=method,grid='pareto')
