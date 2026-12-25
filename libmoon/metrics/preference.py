"""Assigned positive target-ray diagnostics, separate from scalarization weights."""
import numpy as np
import torch
from libmoon.util.ray_boundary import ray_band_state


def _matrix(value,name):
    if isinstance(value,torch.Tensor): value=value.detach().cpu().numpy()
    array=np.asarray(value)
    if array.ndim!=2 or min(array.shape)==0 or array.shape[1]<2 or array.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must be a nonempty real matrix with >=2 columns')
    array=array.astype(np.float64,copy=False)
    if not np.isfinite(array).all(): raise ValueError(f'{name} must be finite')
    return array


def preference_ray_report(objectives,preferences,*,epo_tol=1e-4,pmgda_tol=.01):
    """JSON-safe row-assigned ray errors for nonnegative objective vectors.

    Preferences are strictly positive TARGET RAYS through the origin, not scalar
    objective importance weights. No row matching, normalization of objectives,
    origin shifting, or permutation is performed. All-zero objective rows have
    undefined angles and are rejected. EPO's positive-domain requirement is
    reported separately; its imbalance is KL(normalize(f/pref) || uniform).
    PMGDA residual is Euclidean distance to the assigned ray in original units.
    Passing either diagnostic is not a Pareto optimality or coverage certificate.
    """
    f,p=_matrix(objectives,'objectives'),_matrix(preferences,'preferences')
    if f.shape!=p.shape or (f<0).any() or (f.max(axis=1)<=0).any() or (p<=0).any():
        raise ValueError('Require matching nonnegative nonzero objective rows and strictly positive rays')
    if any(not np.isfinite(t) or t<0 for t in (epo_tol,pmgda_tol)):
        raise ValueError('Tolerances must be finite and nonnegative')
    p_scaled=p/p.max(axis=1,keepdims=True)
    unit=p_scaled/np.linalg.norm(p_scaled,axis=1,keepdims=True)
    scale=f.max(axis=1)
    normalized=f/scale[:,None]
    projection=(normalized*unit).sum(axis=1)
    residual=np.linalg.norm(normalized-projection[:,None]*unit,axis=1)
    perpendicular=residual*scale
    relative=residual/np.linalg.norm(normalized,axis=1)
    angle=np.degrees(np.arctan2(residual,projection))
    logs=np.full_like(f,-np.inf)
    np.log(f,out=logs,where=f>0)
    logs-=np.log(p)
    log_prob=logs-np.logaddexp.reduce(logs,axis=1)[:,None]
    prob=np.exp(log_prob)
    terms=np.zeros_like(f)
    positive=prob>0
    terms[positive]=prob[positive]*(log_prob[positive]+np.log(f.shape[1]))
    imbalance=terms.sum(axis=1).clip(min=0)
    domain=(f>0).all(axis=1)
    epo_pass=domain & (imbalance<=epo_tol)
    band=[ray_band_state(a,b,pmgda_tol,float(c)) for a,b,c in zip(f,p,perpendicular)]
    perpendicular=np.asarray([r[0] for r in band])
    pmgda_pass=np.asarray([r[1] for r in band],dtype=bool)
    if not np.isfinite(perpendicular).all(): raise ValueError('Perpendicular distances overflow; rescale objectives explicitly')
    return dict(angle_degrees=angle.tolist(),perpendicular_distance=perpendicular.tolist(),
        relative_perpendicular_distance=relative.tolist(),epo_imbalance=imbalance.tolist(),
        epo_positive_domain=domain.tolist(),epo_within_tolerance=epo_pass.tolist(),
        pmgda_within_tolerance=pmgda_pass.tolist(),
        summary=dict(points=len(f),mean_angle_degrees=float(angle.mean()),max_angle_degrees=float(angle.max()),
            mean_perpendicular_distance=float(perpendicular.mean()),max_perpendicular_distance=float(perpendicular.max()),
            epo_satisfied=int(epo_pass.sum()),pmgda_satisfied=int(pmgda_pass.sum())),
        settings=dict(epo_tol=float(epo_tol),pmgda_tol=float(pmgda_tol),preference_meaning='positive_target_ray'))
