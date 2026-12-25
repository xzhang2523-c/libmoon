"""Small CPU example: python -m libmoon.manual_tester.run_quick."""

import torch
from libmoon.solver.psl.core_psl import BasePSLSolver
from libmoon.util import get_problem, get_uniform_pref


def main():
    problem = get_problem('ZDT1')
    prefs = get_uniform_pref(n_prob=100, n_obj=problem.n_obj, clip_eps=1e-2)
    solver = BasePSLSolver(problem, solver_name='agg_ls', device='cpu', epoch=10, batch_size=16)
    model, _ = solver.solve()
    with torch.no_grad():
        objectives = problem.evaluate(model(prefs.to(solver.device)))
    print(f'Evaluated {len(objectives)} Pareto candidates; objective shape: {tuple(objectives.shape)}')


if __name__ == '__main__':
    main()
