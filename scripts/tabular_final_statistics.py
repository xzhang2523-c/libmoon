"""Seed-level final tabular summaries; preferences are never independent replicates."""
import numpy as np
from scripts.formal_statistics import interval

POINT_METRICS=('bce','accuracy','balanced_accuracy','true_positive_rate_difference',
               'false_positive_rate_difference','equalized_odds_difference','demographic_parity_difference')


def summarize(records,config,*,replicates=10000,analysis_seed=20260922):
    datasets=[d['id'] for d in config['datasets']];schemes=config['schemes'];seeds=config['evaluation_seeds']
    preferences=config['preference_first_coordinates']
    axes=[datasets,schemes,seeds,preferences]
    if any(not axis or len(set(axis))!=len(axis) for axis in axes) or len(seeds)<2:
        raise ValueError('Unique nonempty rosters and at least two seeds required')
    expected={(d,m,s) for d in datasets for m in schemes for s in seeds};indexed={}
    for record in records:
        key=record['dataset'],record['scheme'],record['seed']
        if key not in expected or key in indexed:raise ValueError('Unexpected or duplicate final seed')
        if record['status'] not in {'completed','algorithm_error','nonfinite','development_failed'}:
            raise ValueError('Unknown terminal final status')
        if record['status']=='completed':
            metrics=record['test_metrics']
            if metrics['split']!='test' or metrics['used_for_selection'] or len(metrics['reports'])!=len(preferences):
                raise ValueError('Complete fixed-preference test metrics required')
            for value in [metrics['test_hv'],metrics['mean_bce']]+[p[name] for p in metrics['reports'] for name in POINT_METRICS]:
                if value is not None and (isinstance(value,bool) or not np.isfinite(value) or value<0):
                    raise ValueError('Invalid test metric')
        elif record['test_metrics'] is not None:
            raise ValueError('Failed/blocked trials cannot contribute quality')
        indexed[key]=record
    def summary(values):
        return interval(values,replicates=replicates,seed=analysis_seed) if all(v is not None for v in values) else None
    groups=[];contrasts=[]
    for dataset in datasets:
        for scheme in schemes:
            rows=[indexed.get((dataset,scheme,seed)) for seed in seeds]
            failed=[s for s,r in zip(seeds,rows) if r is not None and r['status']!='completed']
            missing=[s for s,r in zip(seeds,rows) if r is None]
            complete=not failed and not missing
            quality=None;points=None
            if complete:
                quality={key:summary([r['test_metrics'][key] for r in rows]) for key in ('test_hv','mean_bce')}
                points=[dict(preference=[p,1-p],metrics={name:summary([r['test_metrics']['reports'][i][name] for r in rows])
                        for name in POINT_METRICS}) for i,p in enumerate(preferences)]
            groups.append(dict(dataset=dataset,scheme=scheme,planned=len(seeds),completed=sum(r is not None and r['status']=='completed' for r in rows),
                               failed_seeds=failed,missing_seeds=missing,status='complete' if complete else 'incomplete',
                               quality=quality,per_preference=points))
        left='preference_conditioned';right='independent_fixed_preference_bank'
        if left not in schemes or right not in schemes:continue
        pairs=[(indexed.get((dataset,left,s)),indexed.get((dataset,right,s))) for s in seeds]
        complete=all(a and b and a['status']==b['status']=='completed' for a,b in pairs)
        differences=None
        if complete:
            differences={}
            for metric in ('test_hv','mean_bce'):
                values=[(a['test_metrics'][metric],b['test_metrics'][metric]) for a,b in pairs]
                differences[metric]=summary([a-b for a,b in values]) if all(a is not None and b is not None for a,b in values) else None
        contrasts.append(dict(dataset=dataset,left=left,right=right,difference='left_minus_right',
                              status='complete' if complete else 'incomplete',planned_pairs=len(seeds),quality_difference=differences))
    return dict(unit='independent_final_seed',preferences_are_not_independent_replicates=True,
                bootstrap_replicates=replicates,analysis_seed=analysis_seed,planned=len(expected),recorded=len(indexed),
                interval='Percentile bootstrap of five seed means; paired contrasts bootstrap within-seed differences; no multiplicity adjustment.',
                interpretation='HV measures the whole BCE/EO set; mean BCE averages the fixed preferences within each seed. Pointwise metrics are reported separately. Undefined metrics remain null.',
                groups=groups,paired_contrasts=contrasts)
