"""A small CPU MOBO run; default budgets are a workflow check, not a benchmark."""
import argparse
from pathlib import Path
import numpy as np
import torch
from libmoon.problem.synthetic.zdt import ZDT1
from libmoon.solver.mobo.methods.dirhvego_solver import DirHVEGOSolver
from libmoon.solver.mobo.methods.pslmobo_solver import PSLMOBOSolver
from libmoon.solver.mobo.methods.psldirhvei_solver import PSLDirHVEISolver


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=['dirhvego', 'pslmobo', 'psldirhvei'], default='pslmobo')
    parser.add_argument('--output', type=Path, default=Path('mobo-result.npz'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0); np.random.seed(0)
    problem = ZDT1(n_var=3)
    classes = dict(dirhvego=DirHVEGOSolver, pslmobo=PSLMOBOSolver, psldirhvei=PSLDirHVEISolver)
    options = dict(n_partitions=8, moead_iterations=3) if args.method == 'dirhvego' else dict(n_steps=5, n_candidate=12)
    solver = classes[args.method](problem, torch.rand(4, 3), MAX_FE=7, BATCH_SIZE=2,
                                  ref_point=[1.2, 10.], **options)
    result = solver.solve()
    np.testing.assert_allclose(result['y'], problem.evaluate(result['x']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, x=result['x'], y=result['y'], hv_ref=result['hv_ref'],
             evaluations=list(result['hv']), hv=list(result['hv'].values()), seed=0)
    print(f'{args.method}: {len(result["x"])} evaluations; recorded budgets={list(result["hv"])}; {args.output}')


if __name__ == '__main__':
    main()
