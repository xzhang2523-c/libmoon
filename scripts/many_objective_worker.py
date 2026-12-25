"""Audited DTLZ worker for the separately frozen many-objective protocol."""
from pathlib import Path
import gzip
import hashlib
import json
import random
import time
import traceback

import numpy as np
import torch
from pymoo.problems import get_problem
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from libmoon.problem.synthetic.dtlz import DTLZ1, DTLZ2, DTLZ3, DTLZ4
from libmoon.solver.gradient.methods.base_solver import GradAggSolver
from libmoon.solver.gradient.methods.mgda_solver import MGDAUBSolver
from libmoon.solver.gradient.methods.epo_solver import EPOSolver
from libmoon.solver.gradient.methods.pmgda_solver import PMGDASolver
from libmoon.metrics.preference import preference_ray_report
from scripts.evaluation_costs import CostAudit, run_nsga2
from scripts.audit_cost_events import verify_costs


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def make_problem(task):
    if task['problem'] not in ('dtlz1', 'dtlz2', 'dtlz3', 'dtlz4') or task['objectives'] not in (3, 5):
        raise ValueError('Declared DTLZ family and 3/5 objectives required')
    if task['variables'] != task['objectives'] + 9:
        raise ValueError('Exactly ten tail variables required')
    kwargs = dict(n_var=task['variables'], n_obj=task['objectives'])
    if task['problem'] == 'dtlz4':
        if task['alpha'] != 100:
            raise ValueError('Frozen DTLZ4 alpha must be 100')
        kwargs['alpha'] = task['alpha']
    return dict(dtlz1=DTLZ1, dtlz2=DTLZ2, dtlz3=DTLZ3, dtlz4=DTLZ4)[task['problem']](**kwargs)


def quality(x, y, task, reference, method, preferences):
    m = task['objectives']
    if y.ndim != 2 or y.shape[1] != m or not np.isfinite(y).all():
        raise ValueError('Finite objective matrix with declared dimension required')
    nd = NonDominatedSorting().do(y, only_non_dominated_front=True)
    front = np.unique(y[nd], axis=0)
    igd = float(IGDPlus(reference)(front))
    direct = 0.
    for start in range(0, len(reference), 256):
        chunk = reference[start:start+256]
        direct += np.linalg.norm(np.maximum(front[None]-chunk[:, None], 0), axis=2).min(1).sum()
    np.testing.assert_allclose(igd, direct/len(reference), rtol=1e-11, atol=1e-12)
    tail = x[:, m-1:] - .5
    g = np.square(tail).sum(1)
    if task['problem'] in ('dtlz1', 'dtlz3'):
        g = 100*(tail**2 + 2*np.sin(10*np.pi*tail)**2).sum(1)
    result = dict(hv=float(HV(ref_point=np.array(task['hv_reference']))(front)), igd_plus=igd,
                  nondominated_unique=len(front), nondominated_fraction=len(nd)/len(y),
                  outside_reference_count=int(np.any(y >= np.array(task['hv_reference']), axis=1).sum()),
                  g_min=float(g.min()), g_median=float(np.median(g)), g_max=float(g.max()),
                  ray_status='not_applicable')
    if method in ('epo', 'pmgda'):
        if (y < 0).any() or (np.max(y, axis=1) <= 0).any():
            result['ray_status'] = 'undefined_objective_domain'
        else:
            result.update(ray_status='reported', ray=preference_ray_report(y, preferences))
    return result


def execute(task, method, seed, rate, protocol, run_root, folder, *, phase,
            steps_override=None, progress=None, lp_scaling=False):
    """One attempt, no overwrite and no optimizer-state resume claim."""
    if type(lp_scaling) is not bool or (lp_scaling and method not in ('epo', 'pmgda')):
        raise ValueError('LP scaling requires EPO/PMGDA and a boolean option')
    if phase not in ('calibration', 'development', 'evaluation'):
        raise ValueError('Unknown phase')
    if steps_override is not None and phase != 'calibration':
        raise ValueError('Only calibration may alter the update budget')
    if phase != 'calibration' and seed not in protocol[phase]['seeds']:
        raise ValueError('Seed outside its declared phase')
    if phase == 'calibration' and seed in protocol['development']['seeds'] + protocol['evaluation']['seeds']:
        raise ValueError('Calibration must use a separate seed')
    if method not in [row['id'] for row in protocol['methods']]:
        raise ValueError('Unknown method')
    if method != 'nsga2' and rate not in protocol['development']['learning_rates']:
        raise ValueError('Learning rate outside declared candidates')
    if method == 'nsga2' and rate is not None:
        raise ValueError('NSGA-II has no learning rate')
    size = protocol['budget']['particles']
    steps = protocol['budget']['gradient_updates'] if steps_override is None else steps_override
    budget = size*(steps+1)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    record = dict(task=task['id'], method=method, seed=seed, learning_rate=rate, phase=phase,
                  requested_updates=None if method == 'nsga2' else steps, requested_objective_points=budget,
                  dtype='float64', device='cpu' if method == 'nsga2' else 'cuda', status='running',
                  protocol_sha256=sha(Path(run_root)/'protocol.json'), restart_policy='new_attempt_only', lp_scaling=lp_scaling)
    write(folder/'started.json', record)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no silent CPU fallback')
    torch.cuda.manual_seed_all(seed)
    m = task['objectives']
    initial = np.random.default_rng(seed).uniform(.05, .95, (size, task['variables']))
    prefs = np.maximum(np.random.default_rng(20260929+m).dirichlet(np.ones(m), size=size), .001)
    prefs /= prefs.sum(1, keepdims=True)
    np.savez_compressed(folder/'initial.npz', x=initial, preferences=prefs)
    problem = make_problem(task)
    reference = np.load(Path(run_root)/protocol['reference_fronts'][task['reference_key']]['path'])
    oracle = get_problem(task['problem'], n_var=task['variables'], n_obj=m)
    evaluate = problem.evaluate
    count = [0]
    checkpoint_steps = set(protocol['budget']['checkpoints']) | {steps}
    def observe(x):
        y = evaluate(x)
        if isinstance(x, torch.Tensor) and x.requires_grad and torch.is_grad_enabled():
            step = count[0]
            if step % 100 == 0 and progress:
                progress(step)
            if step in checkpoint_steps:
                np.savez_compressed(folder/f'checkpoint-{step}.npz',
                                    x=x.detach().cpu().numpy(), y=y.detach().cpu().numpy())
            count[0] += 1
        return y
    if method != 'nsga2':
        problem.evaluate = observe
    audit = CostAudit(problem, budget)
    started = time.perf_counter()
    try:
        if method == 'nsga2':
            import pymoo
            if pymoo.__version__ != '0.6.2':
                raise ValueError('Frozen NSGA-II requires pymoo 0.6.2')
            with audit:
                result = run_nsga2(problem, initial, seed, budget)
            record.update(completed_updates=None, stop_reason='objective_point_budget')
        else:
            args = dict(problem=problem, prefs=torch.tensor(prefs, device='cuda'), step_size=rate,
                        n_epoch=steps, tol=None, record_history=False, hv_ref=task['hv_reference'])
            if method in ('ls', 'tche'):
                solver = GradAggSolver(agg_name=method, **args)
            elif method == 'mgda':
                solver = MGDAUBSolver(**args)
            elif method == 'epo':
                solver = EPOSolver(lp_scaling=lp_scaling, **args)
                assert all(lp.eps == 1e-4 for lp in solver.core_solver.epo_lp_arr)
            else:
                solver = PMGDASolver(sigma=.95, h_tol=.01, lp_scaling=lp_scaling, **args)
            with audit:
                result = solver.solve(torch.tensor(initial, device='cuda'))
            torch.cuda.synchronize()
            record.update(completed_updates=result['n_iter'], stop_reason=result['stop_reason'],
                          algorithm_diagnostics=getattr(solver.core_solver, 'diagnostics', {}))
        # Preserve endpoint before any numerical assertion.
        x, y = result['x'], result['y']
        np.savez_compressed(folder/'raw-endpoint.npz', x=x, y=y, initial_x=initial, preferences=prefs)
        assert x.shape == initial.shape and y.shape == (size, m)
        assert np.isfinite(x).all() and np.isfinite(y).all() and ((x >= 0) & (x <= 1)).all()
        if method != 'nsga2':
            assert result['n_iter'] == steps and result['stop_reason'] == 'max_epochs' and count[0] == steps
        np.testing.assert_allclose(y, oracle.evaluate(x), rtol=2e-8, atol=2e-9)
        assert audit.points == budget
        all_x = np.concatenate([e['x'] for e in audit.evaluations])
        all_y = np.concatenate([e['y'] for e in audit.evaluations])
        batch_rows = np.array([len(e['x']) for e in audit.evaluations])
        flags = np.array([e['requires_grad'] for e in audit.evaluations], dtype=bool)
        np.testing.assert_array_equal(all_x[:size], initial)
        np.testing.assert_allclose(all_y, oracle.evaluate(all_x), rtol=2e-8, atol=2e-9)
        verify_costs(audit.events, audit.summary(), batch_rows, expected_points=budget,
                     gradient_points=0 if method == 'nsga2' else size*steps)
        np.savez_compressed(folder/'trajectory.npz', evaluated_x=all_x, evaluated_y=all_y,
                            batch_rows=batch_rows, batch_requires_grad=flags)
        record.update(status='completed', metrics=quality(x, y, task, reference, method, prefs))
        checkpoint_metrics = {}
        if method != 'nsga2':
            np.savez_compressed(folder/f'checkpoint-{steps}.npz', x=x, y=y)
            for path in sorted(folder.glob('checkpoint-*.npz')):
                with np.load(path) as a:
                    np.testing.assert_allclose(a['y'], oracle.evaluate(a['x']), rtol=2e-8, atol=2e-9)
                    checkpoint_metrics[path.stem] = quality(a['x'], a['y'], task, reference, method, prefs)
        record['checkpoint_metrics'] = checkpoint_metrics
    except Exception as exc:
        record.update(status='oom' if isinstance(exc, torch.cuda.OutOfMemoryError) else
                      'invalid_output' if isinstance(exc, AssertionError) else 'algorithm_error',
                      error_type=type(exc).__name__, error=str(exc))
        if isinstance(exc, RuntimeError) and any(s in str(exc).lower() for s in
                ('cuda error', 'device-side assert', 'driver', 'illegal memory')):
            record['status'] = 'infrastructure_error'
        (folder/'error.log').write_text(traceback.format_exc(), encoding='utf-8')
        if audit.evaluations:
            np.savez_compressed(folder/'prefix.npz',
                                x=np.concatenate([e['x'] for e in audit.evaluations]),
                                y=np.concatenate([e['y'] for e in audit.evaluations]))
    record.update(seconds=time.perf_counter()-started, counts=audit.summary())
    with gzip.open(folder/'events.json.gz', 'wt', encoding='utf-8') as stream:
        json.dump(audit.events, stream, separators=(',', ':'))
    record['artifacts'] = {p.name: sha(p) for p in folder.iterdir() if p.is_file()}
    write(folder/'result.json', record)
    return record


def select_rates(records, protocol):
    expected = set((t, m, lr, seed) for t in protocol['development']['tasks']
                   for m in protocol['development']['methods']
                   for lr in protocol['development']['learning_rates'] for seed in protocol['development']['seeds'])
    indexed = {}
    digests = {r['protocol_sha256'] for r in records}
    if len(digests) != 1:
        raise ValueError('Mixed or missing protocol digests')
    for row in records:
        if row['status'] == 'completed' and not all(np.isfinite(row['metrics'][k]) for k in ('hv', 'igd_plus')):
            raise ValueError('Nonfinite selection metric')
        key = (row['task'], row['method'], row['learning_rate'], row['seed'])
        if row['phase'] != 'development' or key not in expected or key in indexed:
            raise ValueError('Unexpected or duplicate development record')
        indexed[key] = row
    if set(indexed) != expected:
        raise ValueError('Incomplete development grid')
    dimensions = {t['id']: t['objectives'] for t in protocol['tasks']}
    selected = {}
    for method in protocol['development']['methods']:
        selected[method] = {}
        for m in (3, 5):
            candidates = []
            for rate in protocol['development']['learning_rates']:
                group = [r for r in records if r['method'] == method and r['learning_rate'] == rate
                         and dimensions[r['task']] == m]
                item = dict(learning_rate=rate, completed=sum(r['status'] == 'completed' for r in group),
                            planned=len(group))
                if item['completed'] == 6:
                    item.update(mean_hv=float(np.mean([r['metrics']['hv'] for r in group])),
                                mean_igd_plus=float(np.mean([r['metrics']['igd_plus'] for r in group])))
                candidates.append(item)
            eligible = [c for c in candidates if c['completed'] == 6]
            choice = dict(status='development_failed', learning_rate=None, candidates=candidates)
            if eligible:
                best = max(c['mean_hv'] for c in eligible)
                winner = min((c for c in eligible if best-c['mean_hv'] <= 1e-12),
                             key=lambda c: (c['mean_igd_plus'], c['learning_rate']))
                choice.update(status='selected', learning_rate=winner['learning_rate'])
            selected[method][str(m)] = choice
    return selected
