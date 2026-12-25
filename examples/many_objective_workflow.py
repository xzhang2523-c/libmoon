"""Solve DTLZ2 with three/five objectives; save and independently verify results."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch
from pymoo.problems import get_problem

from libmoon.metrics import compute_hv
from libmoon.problem.synthetic.dtlz import DTLZ2
from libmoon.solver.gradient.methods.base_solver import GradAggSolver


def exact_small_hv(points, reference):
    """Independent box union, practical only for this eight-point example."""
    volume = 0.
    for size in range(1, len(points) + 1):
        for subset in combinations(range(len(points)), size):
            lower = points[list(subset)].max(axis=0)
            volume += (-1) ** (size + 1) * np.maximum(reference - lower, 0).prod()
    return volume


def verify(path):
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved['metadata']))
        objectives, variables = metadata['objectives'], metadata['variables']
        if objectives not in (3, 5) or variables != objectives + 4:
            raise ValueError('Unexpected tutorial dimensions')
        if metadata['method'] not in ('LS', 'Tche') or metadata['preference_meaning'] != 'scalarization_weights':
            raise ValueError('Unexpected method or preference meaning')
        x, y, weights, reference = (saved[key] for key in ('x', 'y', 'weights', 'reference'))
        assert x.shape == (8, variables) and y.shape == weights.shape == (8, objectives)
        assert np.isfinite(x).all() and ((x >= 0) & (x <= 1)).all()
        assert np.isfinite(y).all() and np.isfinite(weights).all() and (weights > 0).all()
        np.testing.assert_allclose(weights.sum(axis=1), 1., atol=1e-12)
        np.testing.assert_array_equal(reference, np.full(objectives, 3.))
        expected = get_problem('dtlz2', n_var=variables, n_obj=objectives).evaluate(x)
        np.testing.assert_allclose(y, expected, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(saved['hv'], exact_small_hv(expected, reference), rtol=1e-10, atol=1e-10)
        assert int(saved['iterations']) == metadata['epochs'] and metadata['epochs'] > 0
        return dict(status='verified', objectives=objectives, points=len(x),
                    method=metadata['method'], hv=float(saved['hv']),
                    iterations=int(saved['iterations']), training_device=metadata['device'])


def run(path, objectives=3, method='Tche', device='cpu', epochs=100):
    path = Path(path)
    if path.suffix != '.npz' or path.exists():
        raise ValueError('Choose a new .npz output path')
    if objectives not in (3, 5) or epochs < 1 or method not in ('LS', 'Tche'):
        raise ValueError('Use 3/5 objectives, LS/Tche, and a positive epoch budget')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable')
    variables = objectives + 4
    rng = np.random.default_rng(7)
    initial = rng.uniform(.2, .8, (8, variables))
    weights = rng.dirichlet(np.full(objectives, 2.), 8)
    reference = np.full(objectives, 3.)
    solver = GradAggSolver(DTLZ2(n_var=variables, n_obj=objectives),
        torch.tensor(weights, dtype=torch.float64, device=device), agg_name=method,
        step_size=.01, n_epoch=epochs, tol=None, record_history=False, hv_ref=reference)
    result = solver.solve(torch.tensor(initial, dtype=torch.float64, device=device))
    metadata = dict(problem='DTLZ2', objectives=objectives, variables=variables,
                    method=method, device=device, dtype='float64', seed=7, epochs=epochs,
                    preference_meaning='scalarization_weights', torch=torch.__version__)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidental replacement of an earlier result.
    with path.open('xb') as output:
        np.savez(output, x=result['x'], y=result['y'], initial=initial, weights=weights,
                 reference=reference, iterations=result['n_iter'],
                 hv=compute_hv(result['y'], ref_point=reference), metadata=json.dumps(metadata))
    return verify(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--objectives', type=int, choices=(3, 5), default=3)
    parser.add_argument('--method', choices=('LS', 'Tche'), default='Tche')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--epochs', type=int, default=100)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--output', type=Path)
    action.add_argument('--verify', type=Path)
    args = parser.parse_args()
    report = verify(args.verify) if args.verify else run(args.output, args.objectives, args.method, args.device, args.epochs)
    print(json.dumps(report, indent=2))
