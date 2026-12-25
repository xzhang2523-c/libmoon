"""A shared custom-problem workflow, not a matched-budget performance benchmark."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import torch
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.optimize import minimize

from libmoon.problem.synthetic.mop import BaseMOP
from libmoon.solver.gradient.methods import GradientCallbackSolver


def objectives(x):
    u, v = x[:, 0], x[:, 1]
    return np.column_stack((1 + (u - 1)**2 + v**2, 1 + (u + 1)**2 + v**2))


class GradientProblem(BaseMOP):
    def __init__(self):
        super().__init__(n_var=2, n_obj=2, lbound=np.full(2, -2.), ubound=np.full(2, 2.))
        self.problem_name = 'CrossLibraryQuadratics'

    def _evaluate_torch(self, x):
        u, v = x[:, 0], x[:, 1]
        return torch.stack((1 + (u - 1).square() + v.square(),
                            1 + (u + 1).square() + v.square()), dim=1)

    def _evaluate_numpy(self, x):
        return objectives(x)


class PopulationProblem(Problem):
    def __init__(self):
        super().__init__(n_var=2, n_obj=2, xl=-2., xu=2.)

    def _evaluate(self, x, out, *args, **kwargs):
        out['F'] = objectives(x)


def weighted_gradient(*, jacobian, decisions, losses, preferences, iteration):
    return torch.einsum('km,kmn->kn', preferences, jacobian)


def verify(path):
    with np.load(path, allow_pickle=False) as saved:
        results = {}
        for library in ['libmoon', 'pymoo']:
            x, y = saved[f'{library}_x'], saved[f'{library}_y']
            assert x.shape == y.shape == (16, 2)
            assert np.isfinite(x).all() and np.isfinite(y).all()
            assert ((x >= -2) & (x <= 2)).all()
            # Expanded formula, independent of either problem wrapper.
            common = np.sum(x*x, axis=1) + 2
            reference = np.column_stack((common - 2*x[:, 0], common + 2*x[:, 0]))
            np.testing.assert_allclose(y, reference, rtol=1e-12, atol=1e-12)
            results[library] = dict(rows=len(x), objectives_recomputed=True, bounds_valid=True)
        return results


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    initial = np.random.default_rng(7).uniform(-1.5, 1.5, (16, 2))
    first = np.linspace(.1, .9, 16)
    weights = np.column_stack((first, 1-first))
    solver = GradientCallbackSolver(GradientProblem(), weights, weighted_gradient,
                                   preference_meaning='scalarization_weights',
                                   hv_ref=[15., 15.], step_size=.05, n_epoch=80, tol=None)
    gradient_result = solver.solve(torch.tensor(initial.copy(), dtype=torch.float64))
    population_result = minimize(PopulationProblem(),
                                 NSGA2(pop_size=16, sampling=initial.copy()),
                                 termination=('n_gen', 80), seed=7, verbose=False)
    # Retain the whole final population, not only pymoo's selected optimum set.
    population = population_result.pop
    arrays = output/'solutions.npz'
    np.savez(arrays, initial_x=initial, scalarization_weights=weights,
             libmoon_x=gradient_result['x'], libmoon_y=gradient_result['y'],
             pymoo_x=population.get('X'), pymoo_y=population.get('F'))
    checked = verify(arrays)
    report = dict(scope='Custom problem, solve, export and independent final-objective check; no performance ranking.',
                  versions={n: importlib.metadata.version(n) for n in ['libmoon', 'pymoo', 'torch', 'numpy']},
                  device='cpu', dtype='float64', seed=7, points=16,
                  libmoon=dict(method='user weighted-gradient callback with Adam', updates=80,
                               preference_meaning='scalarization_weights'),
                  pymoo=dict(method='NSGA2', generations=80,
                             objective_evaluations=population_result.algorithm.evaluator.n_eval,
                             preferences_supplied=False, exported='entire final population'),
                  budget_note='80 gradient updates and 80 generations are different budgets; no timing or quality ranking.',
                  verification=checked, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  arrays_sha256=hashlib.sha256(arrays.read_bytes()).hexdigest())
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('cross-library-workflow'))
    parser.add_argument('--verify', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.verify) if args.verify else run(args.output), indent=2))
