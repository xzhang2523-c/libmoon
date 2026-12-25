"""Instrument the actual solver and reproduce the frozen first 500 updates."""
from pathlib import Path
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys
import json
import hashlib
from unittest.mock import patch
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_vlmop1 import seed_everything, make_gradient
from scripts.synthetic_suite import objectives, independent_metrics, reference_front
from libmoon.util.problems import get_problem
import libmoon.solver.gradient.methods.base_solver as base


def main():
    source = ROOT/'benchmarks/synthetic-suite'
    output = ROOT/'benchmarks/zdt-adam-trace'
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((source/'config.json').read_text())
    manifest = json.loads((source/'manifest-sha256.json').read_text())
    def verify():
        for name, digest in manifest.items():
            assert hashlib.sha256((source/name).read_bytes()).hexdigest()==digest
        for name, digest in config['source_sha256'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    verify()
    protocol = dict(problems=['ZDT1','ZDT2','ZDT3'], seeds=[0,1], steps=2000,
        baseline_steps=500, device='cpu', dtype='float32', lr=.01,
        purpose='Reproduce baseline then continue the identical optimizer to 2000 updates',
        interpretation='Budget extension diagnostic, not a replacement benchmark or tuned method',
        baseline_config_sha256=hashlib.sha256((source/'config.json').read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        torch=torch.__version__)
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    results=[]
    for name in protocol['problems']:
        for seed in protocol['seeds']:
            seed_everything(seed)
            with np.load(source/'runs'/name/'grad_mgdaub'/f'seed-{seed}'/'arrays.npz') as data:
                initial=data['initial'].copy(); prefs=data['preferences'].copy()
                original_x=data['x'].copy(); original_history=data['objective_history'].copy()
            traces={k:[] for k in ['pre_x','raw_x','gradient','exp_avg','exp_avg_sq','alpha']}
            class TracedAdam(torch.optim.Adam):
                def step(self, closure=None):
                    parameter=self.param_groups[0]['params'][0]
                    traces['pre_x'].append(parameter.detach().numpy().copy())
                    traces['gradient'].append(parameter.grad.detach().numpy().copy())
                    result=super().step(closure)
                    traces['raw_x'].append(parameter.detach().numpy().copy())
                    for key in ['exp_avg','exp_avg_sq']:
                        traces[key].append(self.state[parameter][key].detach().numpy().copy())
                    return result
            solver=make_gradient('grad_mgdaub',get_problem(name,n_var=30),torch.from_numpy(prefs),
                dict(config,steps=protocol['steps']),output)
            solver.hv_ref=np.asarray(config['hv_reference'])
            original_alpha=solver.core_solver.get_alpha
            def traced_alpha(*args, **kwargs):
                alpha=original_alpha(*args, **kwargs)
                traces['alpha'].append(alpha.detach().numpy().copy())
                return alpha
            solver.core_solver.get_alpha=traced_alpha
            with patch.object(base,'Adam',TracedAdam):
                result=solver.solve(torch.from_numpy(initial))
            arrays={key:np.asarray(value) for key,value in traces.items()}
            arrays['alpha']=arrays['alpha'].reshape(protocol['steps'],32,2)
            arrays['post_x']=np.concatenate([arrays['pre_x'][1:],result['x'][None]])
            history=np.asarray(result['y_history'])
            np.testing.assert_array_equal(history[:500],original_history)
            np.testing.assert_array_equal(arrays['post_x'][499],original_x)
            np.testing.assert_array_equal(arrays['post_x'],np.clip(arrays['raw_x'],np.float32(1e-5),np.float32(1-1e-5)))
            # Validate all captured objective values independently, not only final values.
            calculated=objectives(name,arrays['post_x'].reshape(-1,30)).reshape(-1,32,2)
            np.testing.assert_allclose(history,calculated,rtol=1e-5,atol=1e-6)
            # Independently check Adam moment recurrence and raw parameter update.
            previous_m=np.zeros_like(initial,dtype=np.float64)
            previous_v=np.zeros_like(initial,dtype=np.float64)
            max_update_error=0.
            for step in range(protocol['steps']):
                grad=arrays['gradient'][step].astype(np.float64)
                expected_m=.9*previous_m+.1*grad
                expected_v=.999*previous_v+.001*grad**2
                np.testing.assert_allclose(arrays['exp_avg'][step],expected_m,rtol=3e-5,atol=1e-7)
                np.testing.assert_allclose(arrays['exp_avg_sq'][step],expected_v,rtol=3e-5,atol=1e-9)
                expected=arrays['pre_x'][step]-.01*(expected_m/(1-.9**(step+1)))/(np.sqrt(expected_v/(1-.999**(step+1)))+1e-8)
                error=float(np.max(np.abs(expected-arrays['raw_x'][step])))
                assert error<1e-6,error
                max_update_error=max(max_update_error,error)
                previous_m=arrays['exp_avg'][step].astype(np.float64)
                previous_v=arrays['exp_avg_sq'][step].astype(np.float64)
            arrays['objective_history']=history
            np.savez_compressed(output/f'{name}-seed-{seed}.npz',**arrays)
            row=dict(problem=name,seed=seed,baseline_500_bitwise_reproduced=True,
                     max_independent_adam_update_error=max_update_error,checkpoints={})
            for step in [100,500,1000,2000]:
                x=arrays['post_x'][step-1];y=objectives(name,x)
                witness=x.copy();witness[:,1:]=np.float32(1e-5)
                improvement=y[:,1]-objectives(name,witness)[:,1]
                row['checkpoints'][str(step)]=dict(g_mean=float((1+9*x[:,1:].mean(1)).mean()),
                    dominated_by_tail_witness=int((improvement>1e-8).sum()),
                    witness_f2_reduction_mean=float(improvement.mean()),
                    second_weight_mean=float(arrays['alpha'][step-1,:,1].mean()),
                    tail_gradient_abs_mean=float(np.abs(arrays['gradient'][step-1,:,1:]).mean()),
                    tail_second_moment_mean=float(arrays['exp_avg_sq'][step-1,:,1:].mean()),
                    tail_step_abs_mean=float(np.abs(arrays['post_x'][step-1,:,1:]-arrays['pre_x'][step-1,:,1:]).mean()),
                    **independent_metrics(y,reference_front(name)))
            results.append(row)
            print(json.dumps(row),flush=True)
    verify()
    (output/'audit.json').write_text(json.dumps(dict(results=results,original_evidence_unchanged=True,
        all_first_500_updates_bitwise_reproduced=True,moments_and_updates_independently_checked=True),indent=2)+'\n')


if __name__=='__main__':
    main()
