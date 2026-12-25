"""Frozen two-objective suite definitions and independent reference calculations."""
from __future__ import annotations

import numpy as np

PROBLEMS = {
    'VLMOP2': dict(n_var=10, lower=-1.0, upper=1.0, geometry='smooth nonconvex front'),
    'ZDT1': dict(n_var=30, lower=0.0, upper=1.0, geometry='convex front'),
    'ZDT2': dict(n_var=30, lower=0.0, upper=1.0, geometry='nonconvex front'),
    'ZDT3': dict(n_var=30, lower=0.0, upper=1.0, geometry='five disconnected segments; signed objectives'),
}
METHODS = ('grad_ls', 'grad_tche', 'grad_mgdaub', 'grad_epo', 'grad_pmgda')
REGIONS = ((0.0, 0.0830015349), (0.1822287800, 0.2577623634),
           (0.4093136748, 0.4538821041), (0.6183967944, 0.6525117038),
           (0.8233317983, 0.8518328654))


def excluded(problem, method):
    if problem == 'ZDT3' and method == 'grad_epo':
        return 'EPO requires strictly positive objectives; raw ZDT3 has negative Pareto objectives. No objective shift is applied.'
    return None


def objectives(name, x):
    """Independent float64 formulas; do not call the LibMOON problem class."""
    x = np.asarray(x, dtype=np.float64)
    if name == 'VLMOP2':
        shift = 1 / np.sqrt(x.shape[1])
        return np.column_stack((1 - np.exp(-((x-shift)**2).sum(1)),
                                1 - np.exp(-((x+shift)**2).sum(1))))
    f1 = x[:, 0]
    g = 1 + 9 * x[:, 1:].mean(1)
    if name == 'ZDT1':
        f2 = g - np.sqrt(f1*g)
    elif name == 'ZDT2':
        f2 = g - f1**2/g
    elif name == 'ZDT3':
        f2 = g - np.sqrt(f1*g) - f1*np.sin(10*np.pi*f1)
    else:
        raise ValueError(name)
    return np.column_stack((f1, f2))


def reference_front(name, count=2000):
    if count < 5:
        raise ValueError('Reference requires at least five points')
    if name == 'VLMOP2':
        t = np.linspace(-1, 1, count)
        return np.column_stack((1-np.exp(-(t-1)**2), 1-np.exp(-(t+1)**2)))
    if name == 'ZDT3':
        sizes = [count//5]*4 + [count-4*(count//5)]
        f1 = np.concatenate([np.linspace(lo, hi, size) for (lo,hi),size in zip(REGIONS,sizes)])
        return np.column_stack((f1, 1-np.sqrt(f1)-f1*np.sin(10*np.pi*f1)))
    f1 = np.linspace(0, 1, count)
    return np.column_stack((f1, 1-np.sqrt(f1) if name == 'ZDT1' else 1-f1**2))


def independent_metrics(y, reference, ref=(1.1, 1.1)):
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != 2 or not len(y) or not np.isfinite(y).all():
        raise ValueError('Expected finite nonempty 2D objective set')
    unique = np.unique(y, axis=0)
    front = unique[[not np.any(np.all(unique<=p, axis=1) & np.any(unique<p, axis=1)) for p in unique]]
    igd = np.sqrt(((reference[:,None]-front[None])**2).sum(2)).min(1).mean()
    gd = np.sqrt(((y[:,None]-reference[None])**2).sum(2)).min(1).mean()
    eligible = front[np.all(front<np.asarray(ref),axis=1)]
    height, hv = ref[1], 0.0
    for point in eligible[np.argsort(eligible[:,0])]:
        hv += (ref[0]-point[0])*(height-point[1])
        height = point[1]
    return dict(hv=float(hv), igd=float(igd), gd=float(gd), nondominated_unique=len(front))
