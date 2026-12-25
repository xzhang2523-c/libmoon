"""Inherited PSL-DirHV-EI, ZDT1 D8, LHS87 and 200 vector queries."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from libmoon.solver.mobo.upstream_workflow import run_upstream


def zdt1(x):
    g = 1+9*x[:, 1:].mean(1)
    return np.column_stack((x[:, 0], g*(1-np.sqrt(x[:, 0]/g))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--stop-after', type=int)
    a = p.parse_args()
    torch.set_num_threads(1)
    result = run_upstream(zdt1, identity='ZDT1-D8-source-bridge',
        bounds=[np.zeros(8), np.ones(8)], n_obj=2, output=a.output,
        seed=a.seed, checkpoint=a.checkpoint, stop_after=a.stop_after)
    print(json.dumps(dict(completed=result['completed'], hv=result['hv'],
                          elapsed_seconds=result['elapsed_seconds'])))


if __name__ == '__main__': main()
