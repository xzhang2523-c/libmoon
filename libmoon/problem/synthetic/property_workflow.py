"""CPU property examples: LS weights and EPO/PMGDA target rays have distinct meanings."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from libmoon.problem.synthetic.property_cases import CommonQuadratic, make_property_case
from libmoon.metrics import preference_ray_report

CASES=['vlmop2','convex2','convex3','pl_candidate','quasiconvex']
METHODS=['ls','mgda','epo','pmgda']


def preference_grid(n_obj, grid='legacy'):
    if grid == 'expanded':
        return ([[.1,.9],[.3,.7],[.5,.5],[.7,.3],[.9,.1]] if n_obj == 2 else
                [[1/3,1/3,1/3],[.8,.1,.1],[.1,.8,.1],[.1,.1,.8],
                 [.45,.45,.1],[.45,.1,.45],[.1,.45,.45]])
    if grid != 'legacy': raise ValueError('Unknown preference grid')
    return ([[.2,.8],[.5,.5],[.8,.2]] if n_obj == 2 else
            [[.6,.2,.2],[.2,.6,.2],[.2,.2,.6],[1/3,1/3,1/3]])


def pareto_ray_grid(problem, case):
    """Build target rays from explicit Pareto decisions in these analytic cases."""
    if case == 'vlmop2':
        # Interior points avoid zero objectives, required by EPO.
        scalar=np.linspace(-.8,.8,5)/np.sqrt(problem.n_var)
        witnesses=np.repeat(scalar[:,None],problem.n_var,axis=1)
    elif case in ('convex2','convex3','pl_candidate','quasiconvex'):
        weights=np.asarray(preference_grid(problem.n_obj,'expanded'),dtype=np.float64)
        # The monotone log transform preserves the quadratic Pareto set, but
        # not same-weight scalarized minimizers of transformed objectives.
        witnesses=(CommonQuadratic.scalarization_reference(problem,weights)
                   if case=='quasiconvex' else problem.scalarization_reference(weights))
    else:
        raise ValueError('No analytic Pareto construction for this case')
    values=np.asarray(problem.evaluate(witnesses),dtype=np.float64)
    if ((witnesses<problem.lbound).any() or (witnesses>problem.ubound).any()
            or not np.isfinite(values).all() or (values<=0).any()):
        raise ValueError('Pareto witness must yield finite positive feasible objectives')
    return values/values.sum(axis=1,keepdims=True), witnesses, values


def verify_result(path):
    with np.load(path,allow_pickle=False) as saved:
        a={k:saved[k] for k in saved.files}
    m=json.loads(str(a['metadata_json']));p=make_property_case(m['case'])
    x,y,prefs=a['x'],a['y'],a['prefs']
    if x.shape!=(len(prefs),p.n_var) or y.shape!=prefs.shape or not np.isfinite(x).all():
        raise ValueError('Invalid saved shape or decisions')
    if (x<p.lbound).any() or (x>p.ubound).any():raise ValueError('Decision outside box')
    np.testing.assert_allclose(y,p.evaluate(x),atol=1e-12,rtol=1e-12)
    if int(a['n_iter'])!=m['epochs'] or str(a['stop_reason'])!='max_epochs':
        raise ValueError('Expected the saved fixed update budget')
    report=dict(case=m['case'],method=m['method'],preference_meaning=m['preference_meaning'],
        iterations=int(a['n_iter']),trajectories=len(x),objectives_recomputed=True,
        decisions_feasible=True,finite_budget_result=True,pareto_optimality='not_certified')
    if m['method']=='ls':
        if m['preference_meaning']!='simplex_scalarization_weights':raise ValueError('LS weight meaning')
        if m['case'] in ['convex2','convex3','pl_candidate']:
            report['analytic_reference_residual']=p.reference_residual(x,prefs).tolist()
            # Stationarity for the exact saved scalarization, in raw objective units.
            xt=torch.tensor(x,requires_grad=True)
            grad=torch.autograd.grad((p.evaluate(xt)*torch.tensor(prefs)).sum(),xt)[0]
            report['scalarization_gradient_norm']=torch.linalg.vector_norm(grad,dim=1).tolist()
    elif m['method']=='mgda':
        if m['preference_meaning']!='unused_initialization_labels': raise ValueError('MGDA has no input preference')
        from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda
        norms=[]; coefficients=[]
        for row in x:
            xt=torch.tensor(row,requires_grad=True)
            jac=torch.autograd.functional.jacobian(lambda z:p.evaluate(z[None])[0],xt)
            alpha=solve_mgda(jac)
            norms.append(float(torch.linalg.vector_norm(alpha@jac)))
            coefficients.append(alpha.tolist())
        report.update(minimum_norm_convex_gradient=norms, final_simplex_coefficients=coefficients,
                      pareto_stationarity='diagnostic_gradient_norm_not_a_certificate')
    else:
        if m['preference_meaning']!='positive_target_ray':raise ValueError('Ray meaning')
        options={'epo_tol' if m['method']=='epo' else 'pmgda_tol':m['native_tolerance']}
        report['ray_diagnostics']=preference_ray_report(y,prefs,**options)
        report['native_threshold_meaning']='solver_branch_threshold_not_a_convergence_certificate'
    if m.get('preference_grid')=='pareto':
        if m['method'] not in ('epo','pmgda'):
            raise ValueError('Pareto ray grid requires a target-ray method')
        witness_x,witness_y=a['witness_x'],a['witness_y']
        if witness_x.shape!=(len(prefs),p.n_var) or witness_y.shape!=prefs.shape:
            raise ValueError('Pareto witness shape mismatch')
        if (witness_x<p.lbound).any() or (witness_x>p.ubound).any():
            raise ValueError('Pareto witness outside box')
        np.testing.assert_allclose(witness_y,p.evaluate(witness_x),atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose(prefs,witness_y/witness_y.sum(axis=1,keepdims=True),atol=1e-12,rtol=1e-12)
        expected_rays,expected_x,expected_y=pareto_ray_grid(p,m['case'])
        np.testing.assert_allclose(witness_x,expected_x,atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose(witness_y,expected_y,atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose(prefs,expected_rays,atol=1e-12,rtol=1e-12)
        report['target_witnesses']='analytic_pareto_decisions_and_objective_values_recomputed'
    return report


def run_workflow(output,*,case='convex2',method='ls',seed=0,epochs=100,grid='legacy',
                 pmgda_update_rule='directional_backtracking'):
    if case not in CASES or method not in METHODS or epochs<1:raise ValueError('Invalid workflow choice')
    torch.set_num_threads(1);torch.manual_seed(seed)
    p=make_property_case(case)
    if grid=='pareto':
        if method not in ('epo','pmgda'):
            raise ValueError('Pareto ray grid is defined for EPO/PMGDA target-ray inputs')
        values,witness_x,witness_y=pareto_ray_grid(p,case)
    else:
        values=preference_grid(p.n_obj,grid)
    prefs=torch.tensor(values,dtype=torch.float64)
    initial=torch.tensor(np.random.default_rng(seed).uniform(-.8,.8,(len(prefs),p.n_var)),dtype=torch.float64)
    options=dict(step_size=.03,n_epoch=epochs,tol=None,record_history=False,
                 hv_ref=np.full(p.n_obj,1000.))  # Unused for history=False; no HV comparison.
    if method=='ls':
        from libmoon.solver.gradient.methods.base_solver import GradAggSolver
        solver=GradAggSolver(p,prefs,agg_name='ls',**options);native=None
    elif method=='mgda':
        from libmoon.solver.gradient.methods.mgda_solver import MGDAUBSolver
        solver=MGDAUBSolver(p,prefs,**options);native=None
    elif method=='epo':
        from libmoon.solver.gradient.methods.epo_solver import EPOSolver
        solver=EPOSolver(p,prefs,**options);native=float(solver.core_solver.epo_lp_arr[0].eps)
    else:
        from libmoon.solver.gradient.methods.pmgda_solver import PMGDASolver
        solver=PMGDASolver(p,prefs,update_rule=pmgda_update_rule,**options);native=float(solver.h_tol)
    solver.verbose=False
    result=solver.solve(initial)
    m=dict(schema=1,case=case,method=method,seed=seed,epochs=epochs,step_size=.03,
        dtype='float64',device='cpu',optimizer=('direction_preserving_backtracking'
            if method=='pmgda' and pmgda_update_rule in ('directional_backtracking','directional_backtracking_v1') else 'Adam'),native_tolerance=native,
        update_rule=(result.get('update_rule', pmgda_update_rule) if method=='pmgda' else None),
        preference_meaning=('simplex_scalarization_weights' if method=='ls' else
                            'unused_initialization_labels' if method=='mgda' else 'positive_target_ray'),
        preference_grid=grid,
        objective_origin='raw_no_shift_or_normalization',formal_benchmark=False)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('xb') as f:
        witnesses=({'witness_x':witness_x,'witness_y':witness_y} if grid=='pareto' else {})
        np.savez_compressed(f,x=result['x'],y=result['y'],prefs=prefs.numpy(),initial_x=initial.numpy(),
            n_iter=np.array(result['n_iter']),stop_reason=np.array(result['stop_reason']),metadata_json=json.dumps(m),**witnesses)
    return verify_result(output)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--case',choices=CASES,default='convex2');ap.add_argument('--method',choices=METHODS,default='ls')
    ap.add_argument('--seed',type=int,default=0);ap.add_argument('--epochs',type=int,default=100)
    ap.add_argument('--grid',choices=['legacy','expanded','pareto'],default='legacy')
    ap.add_argument('--pmgda-update-rule',choices=['directional_backtracking','directional_backtracking_v1','legacy_adam'],default='directional_backtracking')
    ap.add_argument('--output',type=Path,default=Path('property-result.npz'));ap.add_argument('--verify',type=Path)
    args=ap.parse_args()
    report=verify_result(args.verify) if args.verify else run_workflow(args.output,case=args.case,method=args.method,seed=args.seed,epochs=args.epochs,grid=args.grid,pmgda_update_rule=args.pmgda_update_rule)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
