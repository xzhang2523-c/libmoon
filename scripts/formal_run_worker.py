"""One-shot synthetic worker; callers must freeze the full experiment first.

No CLI is exposed here. Calibration tests use dedicated seeds and small budgets.
Elapsed time includes auditing and is not an API performance measurement.
"""
from pathlib import Path
import hashlib
import time
import traceback
from datetime import datetime, timezone

import numpy as np
import torch
import pymoo

from scripts.benchmark_vlmop1 import make_gradient, seed_everything, write_json, config_digest
from scripts.evaluation_costs import CostAudit, run_nsga2
from scripts.formal_problems import make_problem, independent_objectives
from scripts.formal_metrics import quality, reference_front
from scripts.audit_cost_events import verify_costs


def now():
    return datetime.now(timezone.utc).isoformat()


def execute_run(task, method, seed, learning_rate, config, folder, *, phase, protocol_digest):
    """Create one new attempt; existing directories are never resumed/overwritten."""
    if phase not in {'calibration', 'evaluation'}:
        raise ValueError('Worker phase must be calibration or evaluation')
    if phase == 'calibration' and seed in config['development_seeds'] + config['evaluation_seeds']:
        raise ValueError('Calibration must not consume development or evaluation seeds')
    if phase == 'evaluation' and seed not in config['evaluation_seeds']:
        raise ValueError('Evaluation seed not in frozen protocol')
    methods = {m['id']:m for m in config['methods']}
    if method not in methods and method != 'nsga2':
        raise ValueError('Unknown method')
    external = method == 'nsga2'
    device = config['nsga2']['device'] if external else config['device']
    if config['dtype'] != 'float64' or (external and config['nsga2']['dtype'] != 'float64'):
        raise ValueError('This worker implements the float64 protocol')
    if external:
        expected = dict(device='cpu', dtype='float64', population=config['particles'], offspring=config['particles'],
                        sbx=dict(prob=.9,eta=15,prob_var=.5),pm=dict(prob=.9,eta=20,prob_var='1/n_var'),
                        eliminate_duplicates=True,output='final_population')
        if config['nsga2'] != expected or pymoo.__version__ != '0.6.2' or learning_rate is not None:
            raise ValueError('NSGA-II configuration does not match calibrated adapter')
    elif learning_rate not in config['learning_rates']:
        raise ValueError('Learning rate outside development candidates')
    size, steps = config['particles'], config['updates']
    if type(size) is not int or size < 2 or type(steps) is not int or steps < 1:
        raise ValueError('Invalid population or updates')
    if config['step_tolerance'] is not None or config['objective_transform'] != 'none':
        raise ValueError('Worker requires fixed updates and untransformed objectives')
    problem = make_problem(task)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    identity = dict(phase=phase, task=task['id'], method=method, seed=seed, learning_rate=learning_rate,
                    protocol_digest=protocol_digest)
    record = dict(identity, run_id=config_digest(identity)[:24], attempt=1, started_at=now(),
                  device=device, dtype='float64', requested_updates=None if external else steps,
                  requested_objective_points=size*(steps+1))
    write_json(folder/'started.json', record)
    old_dtype, old_threads = torch.get_default_dtype(), torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    lower, upper = np.asarray(problem.lbound), np.asarray(problem.ubound)
    margin = config['initialization_margin']
    initial = np.random.default_rng(seed).uniform(lower+margin*(upper-lower),upper-margin*(upper-lower),(size,task['n_var']))
    w = np.linspace(config['preference_margin'],1-config['preference_margin'],size)
    preferences = np.column_stack([w,1-w])
    audit = CostAudit(problem,size*(steps+1))
    tick = time.perf_counter()
    try:
        seed_everything(seed)
        torch.set_default_dtype(torch.float64)
        if external:
            with audit:
                result = run_nsga2(problem,initial,seed,audit.point_budget)
            record['completed_updates'] = None
            record['stop_reason'] = 'objective_point_budget'
        else:
            name = 'mgdaub' if method=='mgda' else method
            solver = make_gradient('grad_'+name,problem,torch.tensor(preferences,device=device),
                                   dict(steps=steps,gradient_lr=learning_rate),folder)
            solver.history_timing='pre_update'
            solver.tol=None
            solver.hv_ref=np.asarray(task['hv_ref'])
            options=methods[method]['options']
            if method=='epo':
                assert all(lp.eps==options['eps'] for lp in solver.core_solver.epo_lp_arr)
            if method=='pmgda':
                assert solver.core_solver.h_eps==options['h_tol'] and solver.core_solver.sigma==options['sigma']
            with audit:
                result=solver.solve(torch.tensor(initial,device=device))
            if device=='cuda':torch.cuda.synchronize()
            assert result['n_iter']==steps and result['stop_reason']=='max_epochs'
            record.update(completed_updates=result['n_iter'],stop_reason=result['stop_reason'])
        x,y=result['x'],result['y']
        assert x.shape==(size,task['n_var']) and y.shape==(size,2)
        assert np.isfinite(x).all() and np.isfinite(y).all() and (x>=lower).all() and (x<=upper).all()
        np.testing.assert_allclose(y,independent_objectives(task,x),rtol=1e-10,atol=1e-12)
        all_x=np.concatenate([e['x'] for e in audit.evaluations])
        all_y=np.concatenate([e['y'] for e in audit.evaluations])
        rows=np.array([len(e['x']) for e in audit.evaluations])
        flags=np.array([e['requires_grad'] for e in audit.evaluations],dtype=bool)
        np.testing.assert_array_equal(all_x[:size],initial)
        np.testing.assert_allclose(all_y,independent_objectives(task,all_x),rtol=1e-10,atol=1e-12)
        if not external:
            np.testing.assert_array_equal(all_y[:-size].reshape(steps,size,2),result['y_history'])
        verify_costs(audit.events,audit.summary(),rows,expected_points=audit.point_budget,
                     gradient_points=int(rows[flags].sum()))
        assert int(rows[flags].sum())==(0 if external else size*steps)
        np.savez_compressed(folder/'arrays.npz',initial=initial,preferences=preferences,x=x,y=y,
                            evaluated_x=all_x,evaluated_y=all_y,batch_rows=rows,batch_requires_grad=flags)
        record.update(status='completed',metrics=quality(y,reference_front(task['name'],config['front_samples']),
                                                         task['hv_ref'],method,preferences))
    except Exception as exc:
        status='oom' if isinstance(exc,torch.cuda.OutOfMemoryError) else 'nonfinite' if isinstance(exc,FloatingPointError) else 'invalid_output' if isinstance(exc,AssertionError) else 'algorithm_error'
        record.update(status=status,error_type=type(exc).__name__,error=str(exc))
        (folder/'error.log').write_text(traceback.format_exc(),encoding='utf-8')
        if audit.evaluations:
            np.savez_compressed(folder/'prefix.npz',initial=initial,preferences=preferences,
                                x=np.concatenate([e['x'] for e in audit.evaluations]),
                                y=np.concatenate([e['y'] for e in audit.evaluations]),
                                batch_rows=np.array([len(e['x']) for e in audit.evaluations]),
                                batch_requires_grad=np.array([e['requires_grad'] for e in audit.evaluations],dtype=bool))
    finally:
        torch.set_default_dtype(old_dtype)
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(deterministic,warn_only=warn_only)
    record.update(finished_at=now(),audit_elapsed_seconds=time.perf_counter()-tick,counts=audit.summary())
    write_json(folder/'events.json',audit.events)
    record['artifacts']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()}
    write_json(folder/'result.json',record)
    return record
