"""Finite VLMOP2/quadratic value-only run, fresh-process resume and replay."""
import argparse
import json
import os
from pathlib import Path
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
import torch

from libmoon.solver.zeroth_order_panel import FiniteValueRun, archive_metrics, verify_saved


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--problem', choices=['vlmop2', 'convex2'])
    parser.add_argument('--method', choices=['es_mgda', 'sobol'])
    parser.add_argument('--seed', type=int)
    parser.add_argument('--query-budget', type=int)
    parser.add_argument('--pause-at-queries', type=int)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--verify', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.perf_counter()
    if args.verify:
        if args.output or args.resume:
            parser.error('--verify is separate from running/resuming')
        result = verify_saved(args.verify)
    else:
        if not args.output:
            parser.error('--output is required')
        if args.resume:
            if any(v is not None for v in [args.problem, args.method, args.seed, args.query_budget]):
                parser.error('Resume uses the saved method, problem, seed and total budget')
            run = FiniteValueRun.load(args.resume)
        else:
            run = FiniteValueRun(args.problem or 'vlmop2', args.method or 'es_mgda',
                                 901 if args.seed is None else args.seed,
                                 2000 if args.query_budget is None else args.query_budget)
        result = run.run(pause_at_queries=args.pause_at_queries)
        run.save(args.output)
        result['archive'] = archive_metrics(run.state_dict())
    result['elapsed_seconds'] = time.perf_counter()-started
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
