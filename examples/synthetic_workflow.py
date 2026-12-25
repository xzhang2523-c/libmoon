"""Optimize ZDT1, save diagnostics, then independently reload the result.

Tchebycheff inputs are scalarization weights; EPO/PMGDA inputs are target rays.
MGDA has no assigned-ray objective. This example never equates those meanings.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from libmoon.util import get_problem, get_uniform_pref, synthetic_init
from libmoon.solver.gradient.methods.base_solver import GradAggSolver
from libmoon.metrics import compute_hv, preference_ray_report


SEMANTICS = dict(tche='scalarization_weights', epo='positive_target_ray',
                 pmgda='positive_target_ray', mgda='not_used_by_method')


def diagnostics(arrays, metadata):
    """Recompute final-state diagnostics; does not certify an optimization path."""
    method = metadata['method']
    if metadata['preference_meaning'] != SEMANTICS[method]:
        raise ValueError('Preference meaning does not match the selected method')
    y, prefs = arrays['y'], arrays['prefs']
    if prefs.shape != y.shape or not np.isfinite(prefs).all() or (prefs <= 0).any():
        raise ValueError('This example requires one positive input vector per objective row')
    steps = arrays['step_norm_history']
    n_iter = int(arrays['n_iter'])
    tol = metadata['step_tolerance']
    epochs = metadata['epochs']
    if (not isinstance(epochs, int) or epochs < 1 or
            (tol is not None and (not np.isfinite(tol) or tol < 0))):
        raise ValueError('Invalid epoch budget or step tolerance')
    if steps.shape != (n_iter,) or not 1 <= n_iter <= epochs or not np.isfinite(steps).all() or (steps < 0).any():
        raise ValueError('Invalid step history or iteration count')
    reason = str(arrays['stop_reason'])
    hits = np.flatnonzero(steps <= tol) if tol is not None and tol > 0 else np.array([], dtype=int)
    if reason == 'step_tolerance':
        if hits.tolist() != [n_iter - 1]:
            raise ValueError('Step-tolerance stop is inconsistent with saved steps')
    elif reason != 'max_epochs' or n_iter != epochs or len(hits):
        raise ValueError('Budget stop is inconsistent with saved steps')
    if method in ('epo', 'pmgda'):
        threshold = metadata['native_tolerance']
        if threshold is None or not np.isfinite(threshold) or threshold < 0:
            raise ValueError('Native ray tolerance must be finite and nonnegative')
        options = {'epo_tol' if method == 'epo' else 'pmgda_tol': threshold}
        rays = preference_ray_report(y, prefs, **options)
        satisfied = rays['epo_within_tolerance' if method == 'epo' else 'pmgda_within_tolerance']
        preference = dict(status='evaluated',
            angle_degrees=rays['angle_degrees'], perpendicular_distance=rays['perpendicular_distance'],
            epo_imbalance=rays['epo_imbalance'], epo_positive_domain=rays['epo_positive_domain'],
            mean_angle_degrees=rays['summary']['mean_angle_degrees'],
            max_angle_degrees=rays['summary']['max_angle_degrees'],
            native_criterion='epo_imbalance' if method == 'epo' else 'perpendicular_distance',
            native_tolerance=threshold, within_native_tolerance=satisfied,
            satisfied_points=sum(satisfied), total_points=len(y),
            criterion_meaning='native_branch_threshold_not_a_final_convergence_guarantee')
    else:
        if metadata['native_tolerance'] is not None:
            raise ValueError('This method has no native target-ray tolerance')
        preference = dict(status='not_applicable',
            reason=('Tchebycheff inputs are scalarization weights, not assigned target rays.'
                    if method == 'tche' else 'MGDA does not optimize assigned target rays.'))
    return dict(method=method, preference_meaning=SEMANTICS[method],
        set_metrics=dict(hv=compute_hv(y, ref_point=arrays['hv_ref']), hv_ref=arrays['hv_ref'].tolist()),
        termination=dict(reason=reason, iterations=n_iter, epoch_budget=epochs,
            step_tolerance=tol, final_max_absolute_step=float(steps[-1]),
            meaning='projected_step_stagnation' if reason == 'step_tolerance' else 'update_budget_exhausted'),
        preference=preference, pareto_optimality='not_certified')


def verify_result(path):
    """Read the NPZ on CPU; validate x/y, feasibility and saved report consistency."""
    with np.load(path, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    metadata = json.loads(str(arrays['metadata_json']))
    if metadata['schema_version'] != 1 or metadata['problem'] != 'ZDT1' or metadata['n_var'] != 5:
        raise ValueError('Unsupported workflow archive schema or problem')
    problem = get_problem('ZDT1', n_var=metadata['n_var'])
    x, y = arrays['x'], arrays['y']
    if x.shape != (5, 5) or y.shape != (5, 2) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Invalid final decisions or objectives')
    if (x < problem.lbound).any() or (x > problem.ubound).any():
        raise ValueError('Saved decisions are outside problem bounds')
    np.testing.assert_allclose(y, problem.evaluate(x), rtol=1e-5, atol=1e-6)
    if arrays['hv_ref'].shape != (2,) or not np.isfinite(arrays['hv_ref']).all():
        raise ValueError('Invalid HV reference')
    report = diagnostics(arrays, metadata)
    np.testing.assert_allclose(arrays['hv'], report['set_metrics']['hv'], rtol=1e-12, atol=1e-12)
    if json.loads(str(arrays['report_json'])) != report:
        raise ValueError('Saved report differs from recomputed diagnostics')
    return report


def run_workflow(output, *, method='tche', epochs=30, device='cpu', tol=None):
    if method not in SEMANTICS:
        raise ValueError(f'Unsupported method: {method}')
    torch.manual_seed(0)
    problem = get_problem('ZDT1', n_var=5)
    prefs = get_uniform_pref(5, clip_eps=.05).to(device)
    options = dict(n_epoch=epochs, step_size=.03, tol=tol)
    if method == 'tche':
        solver = GradAggSolver(problem, prefs, agg_name='Tche', **options)
        native_tolerance = None
    elif method == 'epo':
        from libmoon.solver.gradient.methods.epo_solver import EPOSolver
        solver = EPOSolver(problem, prefs, **options)
        native_tolerance = float(solver.core_solver.epo_lp_arr[0].eps)
    elif method == 'pmgda':
        from libmoon.solver.gradient.methods.pmgda_solver import PMGDASolver
        solver = PMGDASolver(problem, prefs, **options)
        native_tolerance = float(solver.h_tol)
    else:
        from libmoon.solver.gradient.methods.mgda_solver import MGDAUBSolver
        solver = MGDAUBSolver(problem, prefs, **options)
        native_tolerance = None
    initial_x = synthetic_init(problem, prefs)
    result = solver.solve(initial_x)
    ref = np.array([1.2, 10.])  # fixed demonstration reference, not a paper benchmark
    arrays = dict(x=result['x'], y=result['y'], prefs=prefs.cpu().numpy(),
        initial_x=initial_x.cpu().numpy(), hv=compute_hv(result['y'], ref_point=ref),
        hv_ref=ref, seed=np.array(0), n_iter=np.array(result['n_iter']),
        stop_reason=np.array(result['stop_reason']), device=np.array(device),
        step_norm_history=np.asarray(result['step_norm_history']))
    metadata = dict(schema_version=1, problem='ZDT1', n_var=5, method=method,
        preference_meaning=SEMANTICS[method], native_tolerance=native_tolerance,
        epochs=epochs, step_size=.03, step_tolerance=tol, optimizer='Adam',
        dtype=str(prefs.dtype), device=device, seed=0,
        objective_units='raw_without_normalization_or_origin_shift')
    if method == 'pmgda':
        metadata['pmgda_sigma'] = float(solver.pmgda_core.sigma)
    report = diagnostics(arrays, metadata)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('wb') as archive:
        np.savez(archive, **arrays, metadata_json=json.dumps(metadata, allow_nan=False),
                 report_json=json.dumps(report, allow_nan=False))
    return verify_result(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('synthetic-result.npz'))
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--method', choices=list(SEMANTICS), default='tche')
    parser.add_argument('--tol', type=float, default=None, help='Projected step tolerance; omitted/0 uses the full budget')
    parser.add_argument('--verify', type=Path, help='Recompute a saved report on CPU without running optimization')
    args = parser.parse_args()
    if args.verify is not None:
        print(json.dumps(verify_result(args.verify), indent=2, allow_nan=False))
        print(f'Verified saved objectives, feasibility and diagnostics: {args.verify}')
        return
    if args.epochs < 1 or (args.tol is not None and (not np.isfinite(args.tol) or args.tol < 0)):
        parser.error('epochs must be positive and tol must be finite and nonnegative')
    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else ('cpu' if args.device == 'auto' else args.device)
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable in this PyTorch environment')
    report = run_workflow(args.output, method=args.method, epochs=args.epochs, device=device, tol=args.tol)
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f'Saved and verified 5 solutions on {device}: {args.output}')


if __name__ == '__main__':
    main()
