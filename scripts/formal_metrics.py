"""Independent two-objective evaluation metrics and development-only selection."""
import itertools
import numpy as np
from libmoon.metrics.preference import preference_ray_report


def reference_front(name,count=10001):
    if count<2:raise ValueError('At least two reference points required')
    t=np.linspace(0,1,count)
    if name=='ZDT1':return np.column_stack([t,1-np.sqrt(t)])
    if name=='ZDT2':return np.column_stack([t,1-t*t])
    if name=='VLMOP2':
        s=2*t-1
        return np.column_stack([1-np.exp(-(s-1)**2),1-np.exp(-(s+1)**2)])
    if name=='DTLZ2':return np.column_stack([np.cos(t*np.pi/2),np.sin(t*np.pi/2)])
    raise ValueError(f'Unsupported formal reference: {name}')


def matrix(value,name):
    a=np.asarray(value,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=2 or not len(a) or not np.isfinite(a).all():
        raise ValueError(f'{name}: finite nonempty two-objective matrix required')
    return a


def igd_plus(values,reference,block_size=256):
    """Mean over references of min ||max(candidate-reference,0)||2."""
    values=matrix(values,'values');reference=matrix(reference,'reference')
    if type(block_size)!=int or block_size<=0:raise ValueError('Positive integer block_size required')
    total=0.
    for start in range(0,len(reference),block_size):
        delta=np.maximum(values[None]-reference[start:start+block_size,None],0)
        total+=np.linalg.norm(delta,axis=2).min(axis=1).sum()
    return float(total/len(reference))


def quality(values,reference,hv_ref=(1.1,1.1),method=None,preferences=None):
    values=matrix(values,'values');reference=matrix(reference,'reference')
    ref=np.asarray(hv_ref,dtype=np.float64)
    if ref.shape!=(2,) or not np.isfinite(ref).all():raise ValueError('Finite two-objective HV reference required')
    dominated=np.array([np.any(np.all(values<=p,axis=1)&np.any(values<p,axis=1)) for p in values])
    front=np.unique(values[~dominated],axis=0)
    eligible=front[np.all(front<ref,axis=1)]
    height=ref[1];hv=0.
    for p in eligible[np.argsort(eligible[:,0])]:
        hv+=(ref[0]-p[0])*(height-p[1]);height=p[1]
    result=dict(hv=float(hv),igd_plus=igd_plus(values,reference),
        nondominated_fraction=float((~dominated).mean()),nondominated_unique=len(front),
        outside_hv_reference=int(np.any(values>ref,axis=1).sum()),
        ray_status='not_applicable',ray=None)
    if method in ['epo','pmgda']:
        if preferences is None:raise ValueError('Assigned rays are required')
        if np.any(values<0) or np.any(np.max(values,axis=1)==0):
            result.update(ray_status='undefined_objective_domain')
        else:
            result.update(ray_status='reported',ray=preference_ray_report(values,preferences,epo_tol=1e-4,pmgda_tol=.01))
    return result


def select_development(records,synthetic,protocol_digest):
    """Require the entire declared grid; never use evaluation seeds or partial means."""
    tasks=[t['id'] for t in synthetic['development_tasks']]
    methods=[m['id'] for m in synthetic['methods']]
    seeds=synthetic['development_seeds'];rates=synthetic['learning_rates']
    expected=set(itertools.product(tasks,methods,seeds,rates))
    indexed={}
    for r in records:
        if r['phase']!='development' or r['protocol_digest']!=protocol_digest:
            raise ValueError('Selection requires one frozen development protocol')
        key=(r['task'],r['method'],r['seed'],r['learning_rate'])
        if key not in expected or key in indexed:raise ValueError('Unexpected or duplicate development record')
        if r['status'] not in ['completed','algorithm_error','nonfinite','invalid_output','timeout','oom','infrastructure_error']:
            raise ValueError('Unknown execution status')
        if r['status']=='completed':
            for metric in ['hv','igd_plus']:
                if not np.isfinite(r['metrics'][metric]) or r['metrics'][metric]<0:
                    raise ValueError('Completed record has invalid quality metrics')
        indexed[key]=r
    if set(indexed)!=expected:raise ValueError('Development grid incomplete; do not select from partial data')
    selected={}
    for method in methods:
        candidates=[]
        for rate in rates:
            group=[indexed[t,method,s,rate] for t in tasks for s in seeds]
            successful=sum(r['status']=='completed' for r in group)
            candidate=dict(learning_rate=rate,completed=successful,planned=len(group),eligible=successful==len(group))
            if candidate['eligible']:
                candidate.update(mean_hv=float(np.mean([r['metrics']['hv'] for r in group])),
                    mean_igd_plus=float(np.mean([r['metrics']['igd_plus'] for r in group])))
            candidates.append(candidate)
        eligible=[r for r in candidates if r['eligible']]
        if not eligible:
            selected[method]=dict(status='development_failed',learning_rate=None,candidates=candidates)
            continue
        maximum=max(r['mean_hv'] for r in eligible)
        tied=[r for r in eligible if maximum-r['mean_hv']<=1e-12]
        winner=min(tied,key=lambda r:(r['mean_igd_plus'],r['learning_rate']))
        selected[method]=dict(status='selected',learning_rate=winner['learning_rate'],candidates=candidates)
    return dict(protocol_digest=protocol_digest,records_used=len(records),phase='development',methods=selected)
