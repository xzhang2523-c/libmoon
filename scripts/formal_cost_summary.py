"""Descriptive call-cost vectors from independently audited run records."""
import numpy as np

FIELDS=('objective_points','objective_batches','gradient_enabled_points','no_grad_points',
        'jacobian_batches','autograd_vjp_calls','autograd_backward_calls','solver_requests',
        'cvxpy_calls','cvxopt_lp_calls','cvxopt_qp_calls','glpk_backend_calls','failed_events')


def key(record):
    return record['task'],record['method'],record['seed'],record['learning_rate']


def aggregate(records,jobs,*,phase):
    if phase not in {'development','evaluation'}:raise ValueError('Separate development and evaluation phases required')
    expected={key(j) for j in jobs}
    if len(expected)!=len(jobs):raise ValueError('Duplicate planned cost jobs')
    indexed={}
    for record in records:
        identity=key(record)
        if record['phase']!=phase or identity not in expected or identity in indexed:
            raise ValueError('Mixed phase, unexpected or duplicate cost record')
        if record['status'] not in {'completed','algorithm_error','nonfinite','invalid_output','timeout','oom',
                                    'infrastructure_error','development_failed'}:
            raise ValueError('Unknown terminal status')
        counts=record.get('counts')
        if counts is not None:
            if any(type(counts.get(f)) is not int or counts[f]<0 for f in FIELDS):
                raise ValueError('Cost fields must be nonnegative integers, not missing or booleans')
            measured=counts['gradient_enabled_points']+counts['no_grad_points']
            if measured>counts['objective_points'] or (record['status']=='completed' and measured!=counts['objective_points']):
                raise ValueError('Saved objective accounting exceeds attempted point count')
        indexed[identity]=record
    groups=[]
    for task,method in sorted({(j['task'],j['method']) for j in jobs}):
        roster=[j for j in jobs if j['task']==task and j['method']==method]
        present=[indexed[key(j)] for j in roster if key(j) in indexed]
        completed=[r for r in present if r['status']=='completed']
        known=[r for r in present if r.get('counts') is not None]
        missing_cost=[dict(seed=r['seed'],learning_rate=r['learning_rate'],status=r['status'])
                      for r in present if r.get('counts') is None]
        complete=len(completed)==len(known)==len(roster)
        def totals(items):
            return {f:sum(r['counts'][f] for r in items) for f in FIELDS} if items else None
        per_run=None
        if complete:
            per_run={f:dict(mean=float(np.mean([r['counts'][f] for r in known])),
                            sample_std=float(np.std([r['counts'][f] for r in known],ddof=1)) if len(known)>1 else None,
                            minimum=min(r['counts'][f] for r in known),maximum=max(r['counts'][f] for r in known))
                     for f in FIELDS}
        groups.append(dict(task=task,method=method,planned=len(roster),recorded=len(present),
                           completed=len(completed),failed=sum(r['status']!='completed' for r in present),
                           missing_runs=len(roster)-len(present),cost_records=len(known),missing_cost_records=missing_cost,
                           full_group_per_run_cost=per_run,
                           recorded_total=totals(known),
                           completed_record_total=totals([r for r in known if r['status']=='completed']),
                           failed_record_total=totals([r for r in known if r['status']!='completed'])))
    known=[r for r in indexed.values() if r.get('counts') is not None]
    return dict(phase=phase,unit='seed_run' if phase=='evaluation' else 'configuration_seed_trial',
                planned=len(jobs),recorded=len(indexed),cost_records=len(known),
                recorded_total={f:sum(r['counts'][f] for r in known) for f in FIELDS} if known else None,
                groups=groups,wall_clock_comparison=False,
                notes=['Call counts are not FLOPs or equal compute.',
                       'solver_requests counts independent calls; backend counters describe nested layers and must not be added to it.',
                       'VJP counts may include preference-constraint derivatives, not only objective Jacobians.',
                       'Failed attempted objective points may exceed saved gradient/no-gradient output rows.',
                       'Missing counters remain unknown; recorded totals cover only known counters.'])
