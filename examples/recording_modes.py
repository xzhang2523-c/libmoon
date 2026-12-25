"""Check full versus history-disabled solver results on an installed package.

This is a workflow check, not a runtime or convergence benchmark.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from libmoon.problem.synthetic.zdt import ZDT1
from libmoon.solver.gradient.methods import EPOSolver, MGDAUBSolver
from libmoon.solver.gradient.methods.base_solver import GradAggSolver
from libmoon.solver.gradient.methods.pmgda_solver import PMGDASolver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--output', type=Path, default=Path('recording-modes.npz'))
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable')
    torch.set_num_threads(1)
    prefs = torch.tensor([[.2, .8], [.5, .5], [.8, .2]], device=args.device, dtype=torch.float64)
    initial = torch.full((3, 4), .3, device=args.device, dtype=torch.float64)
    arrays, rows = {}, []
    for method in ('ls', 'tche', 'mgda', 'epo', 'pmgda'):
        outputs = []
        for enabled in (True, False):
            problem = ZDT1(n_var=4)
            options = dict(step_size=.01, n_epoch=8, tol=None, hv_ref=[1.2, 10.], record_history=enabled)
            if method in ('ls', 'tche'):
                solver = GradAggSolver(problem, prefs, agg_name='LS' if method == 'ls' else 'Tche', **options)
            else:
                solver = {'mgda': MGDAUBSolver, 'epo': EPOSolver, 'pmgda': PMGDASolver}[method](problem, prefs, **options)
            result = solver.solve(initial)
            outputs.append(result)
            label = method + ('_full' if enabled else '_none')
            arrays[label+'_x'] = result['x']
            arrays[label+'_y'] = result['y']
            assert result['n_iter'] == 8 and result['stop_reason'] == 'max_epochs'
            assert all(len(result[k]) == (8 if enabled else 0) for k in ('y_history', 'hv_history', 'step_norm_history'))
            np.testing.assert_allclose(result['y'], problem.evaluate(result['x']), rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(outputs[0]['x'], outputs[1]['x'])
        np.testing.assert_array_equal(outputs[0]['y'], outputs[1]['y'])
        rows.append(dict(method=method, updates=8, final_results_equal=True, disabled_histories_empty=True))
    metadata = dict(purpose='recording_workflow_check', device=args.device, dtype='float64',
        torch=torch.__version__, rows=rows, runtime_measured=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **arrays, initial_x=initial.cpu().numpy(), preferences=prefs.cpu().numpy(),
        hv_ref=np.array([1.2, 10.]), metadata_json=json.dumps(metadata))
    print(json.dumps(metadata))


if __name__ == '__main__':
    main()
