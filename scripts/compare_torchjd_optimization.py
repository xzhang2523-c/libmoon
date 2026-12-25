"""Paired actual-solver runs with only the MGDA weighting implementation replaced."""
from pathlib import Path
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys
import hashlib
import json
import traceback
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.benchmark_vlmop1 import make_gradient, seed_everything, write_json, config_digest
from scripts.synthetic_suite import objectives, reference_front, independent_metrics
from libmoon.util.problems import get_problem


def main():
    source=ROOT/'benchmarks/synthetic-suite'
    output=ROOT/'benchmarks/torchjd-optimization'
    wheel=ROOT/'benchmarks/torchjd-mgda/artifacts/torchjd-0.17.0-py3-none-any.whl'
    wheel_hash=hashlib.sha256(wheel.read_bytes()).hexdigest()
    assert wheel_hash=='5a330e3d6c553a2de1e36a8ea9eaf4b9914a76fad15b8913a6817cdca0159b77'
    sys.path.insert(0,str(wheel))
    from torchjd.aggregation import MGDA
    config=json.loads((source/'config.json').read_text())
    manifest=json.loads((source/'manifest-sha256.json').read_text())
    def verify():
        for name,h in manifest.items():
            assert hashlib.sha256((source/name).read_bytes()).hexdigest()==h
        for name,h in config['source_sha256'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
    verify()
    protocol=dict(baseline_config_digest=config_digest(config),source_sha256=config['source_sha256'],
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        wheel_sha256=wheel_hash,torchjd='0.17.0',epsilon=.001,max_iters=100,
        problems=list(config['problems']),seeds=config['seeds'],steps=500,solutions=32,
        device='cpu',dtype='float32',torch=torch.__version__,lr=.01,
        common_loop='Unmodified GradBaseSolver, weighted-objective backward, Adam, box projection',
        changed_component='TorchJD MGDA.weighting(J) replaces MGDAUBCore.get_alpha',
        comparison='Numerical trajectory/quality comparison; no runtime ranking',
        preserve_failures=True)
    digest=config_digest(protocol)
    if (output/'protocol.json').exists():
        assert json.loads((output/'protocol.json').read_text())==protocol
    write_json(output/'protocol.json',protocol)
    for name in protocol['problems']:
        for seed in protocol['seeds']:
            for implementation in ['libmoon','torchjd']:
                folder=output/'runs'/name/f'seed-{seed}'/implementation
                folder.mkdir(parents=True,exist_ok=True)
                record_path=folder/'result.json'
                if record_path.exists():
                    assert json.loads(record_path.read_text())['protocol_digest']==digest
                    continue
                record=dict(problem=name,seed=seed,implementation=implementation,protocol_digest=digest)
                try:
                    seed_everything(seed)
                    baseline=source/'runs'/name/'grad_mgdaub'/f'seed-{seed}'/'arrays.npz'
                    with np.load(baseline) as old:
                        initial=old['initial'].copy();prefs=old['preferences'].copy()
                        old_x=old['x'].copy();old_history=old['objective_history'].copy()
                    solver=make_gradient('grad_mgdaub',get_problem(name,n_var=initial.shape[1]),
                        torch.from_numpy(prefs),config,folder)
                    solver.hv_ref=np.asarray(config['hv_reference'])
                    if implementation=='torchjd':
                        external=MGDA(epsilon=.001,max_iters=100)
                        def get_alpha(jacobian,losses,idx):
                            return external.weighting(jacobian)
                        # Exercise official weighting/aggregation composition before training.
                        fixture=torch.tensor([[1.,2.,0.],[-2.,1.,3.]])
                        np.testing.assert_array_equal((external.weighting(fixture)@fixture).numpy(),external(fixture).numpy())
                        solver.core_solver.get_alpha=get_alpha
                    solved=solver.solve(torch.from_numpy(initial))
                    x,y=solved['x'],solved['y'];history=np.asarray(solved['y_history'])
                    assert solved['n_iter']==500 and solved['stop_reason']=='max_epochs'
                    spec=config['problems'][name]
                    assert np.isfinite(x).all() and (x>=spec['lower']).all() and (x<=spec['upper']).all()
                    np.testing.assert_allclose(y,objectives(name,x),rtol=1e-5,atol=1e-6)
                    np.testing.assert_array_equal(history[-1],y)
                    if implementation=='libmoon':
                        np.testing.assert_array_equal(x,old_x)
                        np.testing.assert_array_equal(history,old_history)
                    np.savez_compressed(folder/'arrays.npz',x=x,y=y,initial=initial,preferences=prefs,objective_history=history)
                    record.update(status='ok',steps=500,baseline_bitwise_reproduced=implementation=='libmoon',
                        metrics=independent_metrics(y,reference_front(name)),checkpoints=[
                            dict(step=step,**independent_metrics(history[step-1],reference_front(name)))
                            for step in range(50,501,50)])
                except Exception as exc:
                    record.update(status='failed',error=str(exc),error_type=type(exc).__name__)
                    (folder/'error.log').write_text(traceback.format_exc(),encoding='utf-8')
                write_json(record_path,record)
                print(f'{name} seed={seed} {implementation}: {record["status"]}',flush=True)
    verify()


if __name__=='__main__':
    main()
