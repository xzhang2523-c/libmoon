"""Add a problem and a gradient rule without editing LibMOON registries."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from libmoon.problem.synthetic.mop import BaseMOP
from libmoon.solver.gradient.methods import GradientCallbackSolver
from libmoon.metrics import compute_hv


class ShiftedQuadratics(BaseMOP):
    """f1=1+(u-1)^2+v^2; f2=1+(u+1)^2+v^2, on [-2,2]^2."""
    def __init__(self):
        super().__init__(n_var=2, n_obj=2, lbound=np.full(2, -2.), ubound=np.full(2, 2.))
        self.problem_name = 'TutorialShiftedQuadratics'

    def _evaluate_torch(self, x):
        u, v = x[:, 0], x[:, 1]
        return torch.stack((1+(u-1).square()+v.square(), 1+(u+1).square()+v.square()), dim=1)

    def _evaluate_numpy(self, x):
        u, v = x[:, 0], x[:, 1]
        return np.stack((1+(u-1)**2+v**2, 1+(u+1)**2+v**2), axis=1)


def weighted_gradient(*, jacobian, decisions, losses, preferences, iteration):
    """A known weighted-sum rule for teaching the callback, not a new algorithm."""
    return torch.einsum('km,kmn->kn', preferences, jacobian)


def verify(path):
    with np.load(path, allow_pickle=False) as saved:
        x, y, weights, ref = (saved[k] for k in ('x', 'y', 'weights', 'hv_ref'))
        np.testing.assert_allclose(y, ShiftedQuadratics().evaluate(x), rtol=1e-12, atol=1e-12)
        assert np.isfinite(x).all() and (x >= -2).all() and (x <= 2).all()
        np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-12)
        optimum = np.column_stack((weights[:, 0]-weights[:, 1], np.zeros(len(weights))))
        np.testing.assert_allclose(saved['weighted_optimum'], optimum, atol=1e-12)
        # Completing the square gives the exact weighted objective gap.
        gap = np.sum((x-optimum)**2, axis=1)
        np.testing.assert_allclose(saved['weighted_objective_gap'], gap, atol=1e-12)
        np.testing.assert_allclose(saved['hv'], compute_hv(y, ref_point=ref), atol=1e-12)
        metadata = json.loads(str(saved['metadata_json']))
        assert metadata['preference_meaning'] == 'scalarization_weights'
        return dict(points=len(x), iterations=int(saved['n_iter']), max_weighted_objective_gap=float(gap.max()),
                    hv=float(saved['hv']), device=metadata['device'], verification='passed')


def run(output, device='cpu', epochs=80):
    problem = ShiftedQuadratics()
    weights = torch.stack((torch.linspace(.1, .9, 5, dtype=torch.float64),
                           torch.linspace(.9, .1, 5, dtype=torch.float64)), dim=1).to(device)
    x = (torch.rand((5, 2), generator=torch.Generator().manual_seed(7), dtype=torch.float64)*3-1.5).to(device)
    ref = np.array([15., 15.])
    solver = GradientCallbackSolver(problem, weights, weighted_gradient,
        preference_meaning='scalarization_weights', hv_ref=ref, step_size=.05, n_epoch=epochs, tol=None)
    result = solver.solve(x)
    w = weights.cpu().numpy()
    optimum = np.column_stack((w[:, 0]-w[:, 1], np.zeros(len(w))))
    gap = np.sum(w*(result['y']-problem.evaluate(optimum)), axis=1)
    metadata = dict(problem=problem.problem_name, preference_meaning=result['preference_meaning'],
        update_rule=result['update_rule'], device=device, dtype='float64', seed=7, epochs=epochs,
        step_size=.05, callback='weighted_gradient', objective_units='raw',
        weighted_optimum='u=w1-w2; v=0 for nonnegative weights summing to one')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('wb') as stream:
        np.savez(stream, x=result['x'], y=result['y'], initial_x=x.cpu().numpy(), weights=w,
            hv=compute_hv(result['y'], ref_point=ref), hv_ref=result['hv_ref'],
            n_iter=result['n_iter'], stop_reason=result['stop_reason'],
            step_norm_history=result['step_norm_history'], weighted_optimum=optimum,
            weighted_objective_gap=gap, metadata_json=json.dumps(metadata, allow_nan=False))
    return verify(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--output', type=Path, default=Path('custom-result.npz'))
    parser.add_argument('--verify', type=Path)
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.verify)))
    else:
        if args.device == 'cuda' and not torch.cuda.is_available():
            parser.error('CUDA requested but unavailable; select --device cpu explicitly')
        print(json.dumps(run(args.output, args.device, args.epochs)))


if __name__ == '__main__':
    main()
