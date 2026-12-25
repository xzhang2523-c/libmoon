"""Replay frozen MGDA trajectories and run a paired SVGD normalization diagnostic.

Use the CUDA wheel environment. The script imports the installed library, records
its source, and refuses to overwrite output. It never changes the frozen baseline.
This is a targeted development audit, not a paper-method performance comparison.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from unittest.mock import patch
import zipfile

import numpy as np
import torch
import libmoon
from libmoon import benchmark as bench
from libmoon.solver.gradient.methods import base_solver
from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda
from libmoon.solver.gradient.methods.moosvgd_solver import MOOSVGDSolver


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def zdt1_jacobian(x):
    """Closed-form derivative independent of Torch autograd."""
    g = 1 + 9*x[:,1:].mean(axis=1)
    jac = np.zeros((len(x),2,x.shape[1]))
    jac[:,0,0] = 1
    jac[:,1,0] = -.5*np.sqrt(g/x[:,0])
    jac[:,1,1:] = (9/(x.shape[1]-1)*(1-.5*np.sqrt(x[:,0]/g)))[:,None]
    return jac


def replay_mgda(source, output, config, device):
    spec = next(s for s in config['problems'] if s['name'] == 'ZDT1')
    summaries = []
    for seed in config['seeds']:
        old = np.load(source / 'ZDT1' / 'mgda' / f'seed-{seed}' / 'arrays.npz')
        steps = []

        class RecordingAdam(torch.optim.Adam):
            def step(self, closure=None):
                variable = self.param_groups[0]['params'][0]
                before = variable.detach().cpu().numpy().copy()
                gradient = variable.grad.detach().cpu().numpy().copy()
                super().step(closure)
                state = self.state[variable]
                steps.append(dict(x=before, gradient=gradient,
                                  proposed_x=variable.detach().cpu().numpy().copy(),
                                  moment=state['exp_avg'].cpu().numpy().copy(),
                                  second_moment=state['exp_avg_sq'].cpu().numpy().copy()))

        with patch.object(base_solver, 'Adam', RecordingAdam):
            record = bench.run_one(config,spec,seed,'mgda',output / f'seed-{seed}',device)
        if record['status'] != 'completed':
            raise AssertionError(record['error'])
        new = np.load(output / f'seed-{seed}' / 'arrays.npz')
        replay_error = float(np.max(np.abs(new['trace_x']-old['trace_x'])))
        np.testing.assert_allclose(new['trace_x'],old['trace_x'],rtol=1e-10,atol=1e-12)
        arrays = {key: np.stack([step[key] for step in steps]) for key in steps[0]}
        x = arrays['x']
        jac = np.stack([zdt1_jacobian(row) for row in x])
        diff = jac[:,:,0]-jac[:,:,1]
        # Orthogonal projection of zero onto the segment [g2,g1].
        alpha1 = np.clip(-(jac[:,:,1]*diff).sum(axis=-1)/(diff*diff).sum(axis=-1),0,1)
        alpha = np.stack((alpha1,1-alpha1),axis=-1)
        expected_grad = np.einsum('tpm,tpmn->tpn',alpha,jac)
        np.testing.assert_allclose(arrays['gradient'],expected_grad,rtol=1e-10,atol=1e-12)
        library_alpha = np.stack([torch.stack([solve_mgda(j) for j in row]).cpu().numpy()
                                 for row in torch.tensor(jac,device=device)])
        np.testing.assert_allclose(library_alpha,alpha,rtol=1e-10,atol=1e-12)
        # Recompute Adam's bias correction and proposal without calling Adam.
        t = np.arange(1,len(x)+1)[:,None,None]
        m = arrays['moment']/(1-.9**t)
        v = arrays['second_moment']/(1-.999**t)
        proposal = x-config['step_size']*m/(np.sqrt(v)+1e-8)
        np.testing.assert_allclose(arrays['proposed_x'],proposal,rtol=1e-10,atol=1e-12)
        projected = new['trace_x'][1:]
        np.testing.assert_allclose(projected,np.clip(proposal,1e-5,1-1e-5),rtol=1e-10,atol=1e-12)
        actual_step = projected-x
        derivatives = np.einsum('tpmn,tpn->tpm',jac,actual_step)
        raw_derivatives = np.einsum('tpmn,tpn->tpm',jac,-expected_grad)
        hit = new['trace_x'][:,:,0] <= 1e-5+1e-14
        first_hit = [int(np.flatnonzero(hit[:,p])[0]) if hit[:,p].any() else None for p in range(hit.shape[1])]
        final_jac = zdt1_jacobian(new['final_x'])
        final_diff = final_jac[:,0]-final_jac[:,1]
        final_a = np.clip(-(final_jac[:,1]*final_diff).sum(axis=-1)/(final_diff**2).sum(axis=-1),0,1)
        final_grad = final_a[:,None]*final_jac[:,0]+(1-final_a[:,None])*final_jac[:,1]
        summary = dict(seed=seed,replay_max_abs_error=replay_error,
                       gradient_max_abs_error=float(np.max(np.abs(arrays['gradient']-expected_grad))),
                       first_lower_bound_step=first_hit,
                       adam_projected_non_descent_particle_steps=int(np.any(derivatives>1e-12,axis=-1).sum()),
                       raw_mgda_non_descent_particle_steps=int(np.any(raw_derivatives>1e-12,axis=-1).sum()),
                       final_alpha2=(1-final_a).tolist(),
                       final_tail_gradient=final_grad[:,1].tolist(),
                       last_tail_step_abs=np.abs(actual_step[-1,:,1:]).max(axis=1).tolist(),
                       final_tail_max=new['final_x'][:,1:].max(axis=1).tolist(),
                       final_y=new['final_y'].tolist(),final=record['final'])
        arrays.update(alpha=alpha,analytic_jacobian=jac,projected_step=actual_step,
                      objective_directional_derivatives=derivatives)
        np.savez_compressed(output / f'seed-{seed}' / 'adam_states.npz',**arrays)
        write_json(output / f'seed-{seed}' / 'diagnosis.json',summary)
        summaries.append(summary)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; no implicit fallback')
    bench.verify_benchmark(args.baseline)
    config = json.loads((args.baseline / 'protocol.json').read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    write_json(args.output / 'protocol.json',dict(purpose='development_gradient_dynamics',
        baseline=str(args.baseline.resolve()),baseline_manifest_sha256=sha(args.baseline/'manifest.json'),
        baseline_protocol=config,device=args.device,
        intervention='SVGD transport gradient_normalization: none versus particle_l2; raw repulsion; exact MGDA weights',
        mgda='unchanged Adam replay with optimizer-state capture'))
    shutil.copy2(__file__,args.output / 'audit_gradient_dynamics.py')
    package = Path(libmoon.__file__).parent
    with zipfile.ZipFile(args.output/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(package.rglob('*')):
            if path.suffix in ('.py','.json'):
                archive.write(path,'libmoon/'+path.relative_to(package).as_posix())
    manifest = dict(status='running',started_at=datetime.now(timezone.utc).isoformat(),
                    library=str(package),torch=torch.__version__,cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0) if args.device=='cuda' else None)
    write_json(args.output / 'manifest.json',manifest)
    try:
        mgda = replay_mgda(args.baseline,args.output/'mgda-replay',config,args.device)
        records = []
        original_factory = bench.make_solver
        for mode in ('none','particle_l2'):
            def factory(method,problem,prefs,configuration):
                if method == 'svgd':
                    return MOOSVGDSolver(problem,prefs,step_size=configuration['step_size'],
                        n_epoch=configuration['epochs'],tol=None,gradient_normalization=mode)
                return original_factory(method,problem,prefs,configuration)
            with patch.object(bench,'make_solver',factory):
                for spec in config['problems']:
                    for seed in config['seeds']:
                        folder=args.output / 'svgd' / mode / spec['name'] / f'seed-{seed}'
                        record=bench.run_one(config,spec,seed,'svgd',folder,args.device)
                        record['gradient_normalization']=mode
                        if record['status']=='completed':
                            arrays=np.load(folder/'arrays.npz')
                            frozen=np.load(args.baseline/spec['name']/'svgd'/f'seed-{seed}'/'arrays.npz')
                            np.testing.assert_array_equal(arrays['initial_x'],frozen['initial_x'])
                            if mode=='none':
                                np.testing.assert_allclose(arrays['trace_x'],frozen['trace_x'],rtol=1e-10,atol=1e-12)
                            problem=bench.get_problem(spec['name'],n_var=spec['n_var'])
                            for x,y in zip(arrays['trace_x'],arrays['trace_y']):
                                np.testing.assert_allclose(problem.evaluate(x),y,rtol=1e-10,atol=1e-12)
                            assert np.all(arrays['trace_x']>=problem.lbound) and np.all(arrays['trace_x']<=problem.ubound)
                        records.append(record)
                        print(f"{mode} {spec['name']} seed={seed}: {record['status']} {record['final']}",flush=True)
        write_json(args.output/'results.json',dict(mgda=mgda,svgd=records))
        manifest['status']='completed' if all(r['status']=='completed' for r in records) else 'completed_with_failures'
    except Exception:
        manifest['status']='failed'
        raise
    finally:
        manifest['finished_at']=datetime.now(timezone.utc).isoformat()
        manifest['files']={p.relative_to(args.output).as_posix():sha(p) for p in sorted(args.output.rglob('*'))
                           if p.is_file() and p.name!='manifest.json'}
        write_json(args.output/'manifest.json',manifest)


if __name__ == '__main__':
    main()
