"""Predeclared seed-level summaries; incomplete groups never receive main quality."""
import numpy as np

CONTRASTS=[('tche','ls'),('epo','tche'),('pmgda','tche'),('mgda','tche'),('nsga2','tche')]
METRICS=('hv','igd_plus')
TERMINAL={'completed','algorithm_error','nonfinite','invalid_output','timeout','oom',
          'infrastructure_error','development_failed'}


def interval(values, *, replicates=10000, seed=20260922):
    values=np.asarray(values,dtype=float)
    if values.ndim!=1 or len(values)<2 or not np.isfinite(values).all():
        raise ValueError('At least two finite seed-level values required')
    if type(replicates) is not int or replicates<1:raise ValueError('Positive bootstrap replicates required')
    draws=np.random.default_rng(seed).integers(0,len(values),size=(replicates,len(values)))
    lo,hi=np.quantile(values[draws].mean(axis=1),[.025,.975],method='linear')
    return dict(n=len(values),mean=float(values.mean()),sample_std=float(values.std(ddof=1)),
                mean_ci95=[float(lo),float(hi)])


def summarize(records, tasks, methods, seeds, *, replicates=10000, analysis_seed=20260922):
    if len(seeds)<2 or len(set(seeds))!=len(seeds):raise ValueError('Unique seed roster required')
    if len(set(tasks))!=len(tasks) or len(set(methods))!=len(methods):raise ValueError('Duplicate group roster')
    expected={(t,m,s) for t in tasks for m in methods for s in seeds}
    indexed={}
    for record in records:
        key=record['task'],record['method'],record['seed']
        if key not in expected or key in indexed:raise ValueError('Unexpected or duplicate record')
        if record['status'] not in TERMINAL:raise ValueError('Unknown terminal status')
        if record['status']=='completed':
            for metric in METRICS:
                value=record['metrics'][metric]
                if not np.isfinite(value) or value<0:raise ValueError('Invalid completed metric')
        indexed[key]=record
    groups=[];contrasts=[]
    for task in tasks:
        for method in methods:
            group=[indexed.get((task,method,s)) for s in seeds]
            successful=[r for r in group if r is not None and r['status']=='completed']
            failed=[s for s,r in zip(seeds,group) if r is not None and r['status']!='completed']
            missing=[s for s,r in zip(seeds,group) if r is None]
            complete=len(successful)==len(seeds)
            quality={m:interval([r['metrics'][m] for r in successful],replicates=replicates,seed=analysis_seed)
                     for m in METRICS} if complete else None
            groups.append(dict(task=task,method=method,planned=len(seeds),completed=len(successful),
                               failed_seeds=failed,missing_seeds=missing,completion_rate=len(successful)/len(seeds),
                               status='complete' if complete else 'incomplete',quality=quality))
        for left,right in CONTRASTS:
            if left not in methods or right not in methods:continue
            pairs=[(indexed.get((task,left,s)),indexed.get((task,right,s))) for s in seeds]
            available=[s for s,(a,b) in zip(seeds,pairs) if a and b and a['status']==b['status']=='completed']
            complete=len(available)==len(seeds)
            differences={m:interval([a['metrics'][m]-b['metrics'][m] for a,b in pairs],
                                    replicates=replicates,seed=analysis_seed) for m in METRICS} if complete else None
            contrasts.append(dict(task=task,left=left,right=right,difference='left_minus_right',
                                  planned_pairs=len(seeds),available_pair_seeds=available,
                                  status='complete' if complete else 'incomplete',quality_difference=differences))
    return dict(unit='seed',bootstrap_replicates=replicates,analysis_seed=analysis_seed,
                interval='percentile bootstrap of seed means; linear 2.5/97.5 percentiles',
                resampling='same deterministic seed-index draws per group; paired contrasts resample differences',
                multiple_testing='No multiplicity-adjusted significance claim',
                hv_direction='higher is better; positive paired difference favors left',
                igd_plus_direction='lower is better; negative paired difference favors left',
                planned=len(expected),recorded=len(indexed),groups=groups,contrasts=contrasts)
