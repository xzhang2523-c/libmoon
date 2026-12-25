"""Whole-validation evaluation and joint checkpoint selection for tabular schemes."""
import itertools
import numpy as np
import torch
from pymoo.indicators.hv import HV
from libmoon.metrics.fairness import binary_fairness_report


def evaluate_validation(models,dataset,preferences,*,batch_size=128):
    if getattr(dataset,'split',None)!='val':raise ValueError('Checkpoint selection only accepts the validation split')
    prefs=np.asarray(preferences,dtype=np.float32)
    if prefs.ndim!=2 or prefs.shape[1]!=2 or not len(prefs) or not np.isfinite(prefs).all() or np.any(prefs<=0) or not np.allclose(prefs.sum(1),1):
        raise ValueError('Positive simplex preference rows required')
    if len(models) not in {1,len(prefs)}:raise ValueError('Use one conditioned model or one full model per preference')
    if type(batch_size) is not int or batch_size<1 or not len(dataset.x):raise ValueError('Nonempty validation data and positive batch size required')
    labels=dataset.y.detach().cpu().numpy();groups=dataset.s.detach().cpu().numpy()
    outputs=[];reports=[];points=[]
    for index,pref in enumerate(prefs):
        model=models[0] if len(models)==1 else models[index]
        was_training=model.training;model.eval()
        device=next(model.parameters()).device
        try:
            with torch.no_grad():
                logits=torch.cat([model(dataset.x[start:start+batch_size].to(device),
                                        torch.tensor(pref,device=device))['logits']
                                  for start in range(0,len(dataset.x),batch_size)]).cpu().numpy()
        finally:model.train(was_training)
        if not np.isfinite(logits).all():raise FloatingPointError('Nonfinite validation logits')
        # Stable independent BCE over all rows, not an unweighted batch average.
        values=logits.astype(np.float64)
        bce=float(np.mean(np.logaddexp(0,values)-labels*values))
        report=binary_fairness_report(logits,labels,groups,threshold=.5)
        positives=int((labels==1).sum());negatives=int((labels==0).sum())
        tp=sum(g['tp'] for g in report['groups'].values())
        tn=sum(g['tn'] for g in report['groups'].values())
        balanced=.5*(tp/positives+tn/negatives) if positives and negatives else None
        report.update(bce=bce,balanced_accuracy=balanced)
        reports.append(report);outputs.append(logits)
        points.append([bce,report['equalized_odds_difference']])
    valid=all(point[1] is not None for point in points)
    hv=float(HV(ref_point=np.array([1.,1.]))(np.asarray(points,dtype=float))) if valid else None
    return dict(split='val',logits=np.stack(outputs),labels=labels.copy(),sensitive=groups.copy(),
                row_indices=np.asarray(dataset.row_indices).copy(),preferences=prefs.copy(),
                reports=reports,selection_hv=hv,mean_bce=float(np.mean([p[0] for p in points])),
                selection_status='valid' if valid else 'undefined_group_condition',
                selection_hv_reference=[1.,1.],threshold=.5,
                validation_forward_examples=len(dataset.x)*len(prefs))


def select_configuration(records,*,dataset,scheme,seeds,learning_rates,max_epochs):
    """One shared learning rate/epoch across development seeds and all bank models."""
    expected=set(itertools.product(seeds,learning_rates,range(1,max_epochs+1)))
    if len(expected)!=len(seeds)*len(learning_rates)*max_epochs or not expected:
        raise ValueError('Unique nonempty development grid required')
    indexed={}
    for record in records:
        if record['phase']!='development' or record['split']!='val' or record['dataset']!=dataset or record['scheme']!=scheme:
            raise ValueError('Selection requires one development validation scheme')
        key=record['seed'],record['learning_rate'],record['epoch']
        if key not in expected or key in indexed:raise ValueError('Unexpected or duplicate validation record')
        if record['status'] not in {'completed','algorithm_error','nonfinite','invalid_validation','not_run_after_failure'}:
            raise ValueError('Unknown validation status')
        if record['status']=='completed':
            if any(record.get(m) is None or not np.isfinite(record[m]) or record[m]<0 for m in ['selection_hv','mean_bce']):
                raise ValueError('Completed validation requires finite HV and BCE')
        indexed[key]=record
    if set(indexed)!=expected:raise ValueError('Development validation grid incomplete')
    candidates=[]
    for lr,epoch in itertools.product(learning_rates,range(1,max_epochs+1)):
        group=[indexed[s,lr,epoch] for s in seeds]
        successful=sum(r['status']=='completed' for r in group)
        candidate=dict(learning_rate=lr,epoch=epoch,completed_seeds=successful,eligible=successful==len(seeds))
        if candidate['eligible']:
            candidate.update(mean_validation_hv=float(np.mean([r['selection_hv'] for r in group])),
                             mean_validation_bce=float(np.mean([r['mean_bce'] for r in group])))
        candidates.append(candidate)
    eligible=[c for c in candidates if c['eligible']]
    winner=min(eligible,key=lambda c:(-c['mean_validation_hv'],c['mean_validation_bce'],c['epoch'],c['learning_rate'])) if eligible else None
    return dict(dataset=dataset,scheme=scheme,status='selected' if winner else 'development_failed',
                learning_rate=winner['learning_rate'] if winner else None,epoch=winner['epoch'] if winner else None,
                selection=winner,candidates=candidates,records_used=len(records),split='val')
