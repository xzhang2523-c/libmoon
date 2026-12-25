"""Audit saved MGDA ZDT solutions; witnesses are diagnostics, never benchmark replacements."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.synthetic_suite import objectives
from libmoon.util.problems import get_problem
from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda
from libmoon.solver.gradient.methods.box_mgda_solver import box_mgda_direction


def jacobian(name, x):
    """Analytic ZDT1/2/3 Jacobian, independently checked against autograd."""
    x = np.asarray(x, dtype=np.float64)
    a = x[:, 0]
    g = 1 + 9*x[:, 1:].mean(1)
    j = np.zeros((len(x), 2, x.shape[1]))
    j[:, 0, 0] = 1
    if name == 'ZDT2':
        j[:, 1, 0] = -2*a/g
        dg = 1 + a*a/(g*g)
    else:
        j[:, 1, 0] = -.5*np.sqrt(g/a)
        dg = 1 - .5*np.sqrt(a/g)
        if name == 'ZDT3':
            j[:, 1, 0] -= np.sin(10*np.pi*a) + 10*np.pi*a*np.cos(10*np.pi*a)
    j[:, 1, 1:] = dg[:, None]*9/(x.shape[1]-1)
    return j


def main():
    source = ROOT/'benchmarks/synthetic-suite'
    output = ROOT/'benchmarks/zdt-stationarity'
    output.mkdir(parents=True, exist_ok=True)
    # Verify every original artifact before analysis, and again after it.
    manifest = json.loads((source/'manifest-sha256.json').read_text())
    def verify():
        for name, digest in manifest.items():
            assert hashlib.sha256((source/name).read_bytes()).hexdigest() == digest, name
    verify()
    torch.set_num_threads(1)
    rows, evidence = [], {}
    floor = float(np.float32(1e-5))
    ceiling = float(np.float32(1-1e-5))
    for name in ['ZDT1', 'ZDT2', 'ZDT3']:
        for seed in range(5):
            path = source/'runs'/name/'grad_mgdaub'/f'seed-{seed}'/'arrays.npz'
            with np.load(path, allow_pickle=False) as raw:
                x = raw['x'].astype(np.float64)
            y = objectives(name, x)
            j = jacobian(name, x)
            xt = torch.tensor(x, dtype=torch.float64, requires_grad=True)
            yt = get_problem(name, n_var=x.shape[1]).evaluate(xt)
            jt = torch.stack([torch.autograd.grad(yt[:, k].sum(), xt, retain_graph=True)[0]
                              for k in range(2)], dim=1)
            np.testing.assert_allclose(j, jt.detach().numpy(), rtol=1e-10, atol=1e-10)
            # Independent two-objective simplex minimizer; compare actual core.
            delta = j[:, 0]-j[:, 1]
            alpha = np.clip(-(j[:, 1]*delta).sum(1)/(delta*delta).sum(1), 0, 1)
            actual = np.stack([solve_mgda(item).detach().numpy() for item in jt])
            np.testing.assert_allclose(actual[:, 0], alpha, rtol=1e-10, atol=1e-10)
            weighted = alpha[:, None]*j[:, 0]+(1-alpha[:, None])*j[:, 1]
            # Unit projected raw-gradient probe is NOT a replay of Adam moments.
            projected = np.clip(x-weighted, floor, ceiling)-x
            slopes = np.einsum('pmv,pv->pm', j, projected)
            direction, _, gap = box_mgda_direction(jt.detach(), xt.detach(),
                torch.full((x.shape[1],), floor, dtype=torch.float64),
                torch.full((x.shape[1],), ceiling, dtype=torch.float64))
            # Hold f1 exactly fixed and minimize all tail coordinates.
            witness = x.copy()
            witness[:, 1:] = floor
            witness_y = objectives(name, witness)
            assert np.array_equal(y[:, 0], witness_y[:, 0])
            assert np.all(witness_y[:, 1] <= y[:, 1]+1e-12)
            for i in range(len(x)):
                rows.append(dict(problem=name, seed=seed, solution=i, f1=y[i, 0],
                    g=1+9*x[i, 1:].mean(), alpha_first=alpha[i],
                    gradient_norm=float(np.linalg.norm(weighted[i])),
                    projected_norm=float(np.linalg.norm(projected[i])),
                    projected_f1_slope=slopes[i, 0], projected_f2_slope=slopes[i, 1],
                    box_direction_norm=float(direction[i].norm()), box_dual_gap=float(gap[i]),
                    witness_f2_reduction=y[i, 1]-witness_y[i, 1],
                    dominated_by_witness=bool(y[i, 1]-witness_y[i, 1]>1e-8)))
            prefix = f'{name}_{seed}_'
            evidence.update({prefix+k: v for k, v in dict(x=x, y=y, jacobian=j,
                projected_probe=projected, box_direction=direction.numpy(),
                witness=witness, witness_y=witness_y).items()})
    np.savez_compressed(output/'evidence.npz', **evidence)
    with (output/'solutions.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {}
    for name in ['ZDT1', 'ZDT2', 'ZDT3']:
        group = [r for r in rows if r['problem']==name]
        summary[name] = dict(solutions=len(group),
            f1_at_lower=int(sum(r['f1']==floor for r in group)),
            dominated_by_witness=sum(r['dominated_by_witness'] for r in group),
            witness_f2_reduction_mean=float(np.mean([r['witness_f2_reduction'] for r in group])),
            box_direction_norm_max=max(r['box_direction_norm'] for r in group),
            projected_norm_mean=float(np.mean([r['projected_norm'] for r in group])),
            projected_f2_slope_max=max(r['projected_f2_slope'] for r in group))
    verify()
    result = dict(summary=summary, original_artifacts_verified=len(manifest),
        original_manifest_sha256=hashlib.sha256((source/'manifest-sha256.json').read_bytes()).hexdigest(),
        gradients_match_autograd=True, mgda_weights_match_independent_formula=True,
        original_evidence_unchanged=True, dominance_tolerance=1e-8,
        note='Float64 probes of saved float32 points. No Adam trajectory replay or benchmark substitution.')
    (output/'audit.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    paths = [Path(__file__), ROOT/'scripts/synthetic_suite.py',
        ROOT/'libmoon/solver/gradient/methods/core/mgda_core.py',
        ROOT/'libmoon/solver/gradient/methods/box_mgda_solver.py']
    (output/'source-sha256.json').write_text(json.dumps({p.relative_to(ROOT).as_posix():
        hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
