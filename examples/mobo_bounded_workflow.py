"""VLMOP2-D5 finite-query flow, explicit physical [-2,2] bounds."""
import argparse
import json

import numpy as np

from libmoon.problem.synthetic.vlmop import VLMOP2
from libmoon.solver.mobo.bounded_workflow import resume_bounded, run_bounded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=['dirhvego', 'sobol', 'mobo_osd', 'stage_bo', 'mocobo', 'jes'])
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--budget', type=int)
    parser.add_argument('--initial', type=int, help='Initial queries included in the total budget')
    parser.add_argument('--batch', type=int, help='Adaptive or subsequent Sobol batch size')
    parser.add_argument('--resume', help='Existing checkpoint.json; output must be a new directory')
    parser.add_argument('--stop-after', type=int, help='Cumulative successful queries at a complete batch boundary')
    args = parser.parse_args()
    if args.resume and any(v is not None for v in (args.method, args.seed, args.budget, args.initial, args.batch)):
        parser.error('Resume uses saved method, seed, total budget, initial and batch; omit their flags')
    problem = VLMOP2(n_var=5, lbound=-2*np.ones(5), ubound=2*np.ones(5))
    contract = dict(identity='vlmop2_d5_m2_physical_pm2.v1', bounds=[problem.lbound, problem.ubound],
                    n_obj=2, reference=[1.,1.], output=args.output, stop_after=args.stop_after)
    if args.resume:
        result = resume_bounded(problem.evaluate, args.resume, **contract)
    else:
        result = run_bounded(problem.evaluate, **contract, method=args.method or 'dirhvego',
                             seed=23 if args.seed is None else args.seed,
                             budget=12 if args.budget is None else args.budget,
                             initial=6 if args.initial is None else args.initial,
                             batch=2 if args.batch is None else args.batch)
    print(json.dumps(result))


if __name__ == '__main__': main()
