"""One conditional VLMOP2 model with explicit complete-state recovery."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from libmoon.problem.synthetic.vlmop import VLMOP2
from libmoon.solver.psl.workflow import ConditionalPSLWorkflow
from libmoon.util.prefs import get_uniform_pref


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--updates', type=int, default=3000, help='Additional updates')
    p.add_argument('--rule', choices=['ls', 'tche', 'epo', 'pmgda', 'svh_psl'], default='tche')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--checkpoint-every', type=int, default=0,
                   help='Save at this many completed updates; 0 saves only at the end')
    a = p.parse_args()
    if a.updates < 0: p.error('updates must be nonnegative')
    if a.checkpoint_every < 0: p.error('checkpoint-every must be nonnegative')
    torch.set_num_threads(1)
    a.output.mkdir(parents=True, exist_ok=False)
    solver = ConditionalPSLWorkflow(VLMOP2(10), identity='VLMOP2-D10-source-bridge',
                                    seed=a.seed, rule=a.rule, batch_size=128)
    if a.checkpoint: solver.load(a.checkpoint)
    if a.checkpoint_every:
        solver.save(a.output/'checkpoint.pt')
    try:
        for _ in range(a.updates):
            solver.step()
            if a.checkpoint_every and solver.completed % a.checkpoint_every == 0:
                solver.save(a.output/'checkpoint.pt')
    except Exception:
        if solver.last_failure is not None:
            (a.output/'failure.json').write_text(json.dumps(solver.last_failure, indent=2, allow_nan=False)+'\n',
                                                 encoding='utf-8')
        raise
    solver.save(a.output/'checkpoint.pt')
    prefs = get_uniform_pref(20, 2, clip_eps=.01)
    x, y = solver.predict(prefs)
    np.savez(a.output/'prediction.npz', preferences=prefs.numpy(), x=x, y=y)
    print(json.dumps(dict(updates=solver.completed, conditional_models=1,
                          predictions=len(x), checkpoint=str(a.output/'checkpoint.pt'))))


if __name__ == '__main__': main()
