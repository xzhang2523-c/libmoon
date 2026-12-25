"""Controlled arithmetic sensitivity probes on frozen VLMOP1 source.

Run against the unchanged benchmark source before applying solver changes.
Choose a one-ULP training-loss perturbation or an equivalent sum-of-squares
evaluation. This probes sensitivity; it does not identify cross-host drift.
"""
from __future__ import annotations

import hashlib
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_vlmop1 import run_one, source_hashes, write_json
from libmoon.problem.synthetic.vlmop import VLMOP1
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=['loss-ulp', 'squared-sum'], default='loss-ulp')
    args = parser.parse_args()
    baseline = ROOT / 'benchmarks/vlmop1-complete'
    destination = ROOT / 'docs/validation/vlmop1-diagnosis' / ('roundoff' if args.variant == 'loss-ulp' else 'squared-sum')
    frozen = json.loads((baseline / 'config.json').read_text())
    if source_hashes() != frozen['source_sha256']:
        raise ValueError('This probe requires the unchanged frozen benchmark source')
    original = VLMOP1._evaluate_torch

    def perturbed(self, x):
        if args.variant == 'squared-sum' and torch.is_grad_enabled() and x.requires_grad:
            shift = 1 / np.sqrt(self.n_var)
            return torch.stack((((x - shift) ** 2).sum(dim=1) / 4,
                                ((x + shift) ** 2).sum(dim=1) / 4), dim=1)
        value = original(self, x)
        if args.variant == 'loss-ulp' and torch.is_grad_enabled() and value.requires_grad:
            detached = value.detach()
            delta = torch.nextafter(detached, torch.full_like(detached, float('inf'))) - detached
            return value + delta
        return value

    # Every training loss is advanced by one ULP; its autograd derivative is
    # unchanged. Initial/final evaluation and saved checkpoint objectives use
    # the unmodified formula, so all reported metrics refer to the same task.
    VLMOP1._evaluate_torch = perturbed
    rows = []
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'probe-source.py').write_bytes(Path(__file__).read_bytes())
    try:
        for method, seed in [('grad_ls', 0), ('grad_pmgda', 1), ('grad_moosvgd', 0)]:
            output = destination / method
            config = dict(frozen, methods=[method], seeds=[seed], diagnostic=dict(
                variant=args.variant,
                intervention=('one float32 ULP toward positive infinity; derivative unchanged'
                              if args.variant == 'loss-ulp' else 'sum of squares instead of squared norm during training; same exact-real formula'),
                probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
            write_json(output / 'config.json', config)
            record = run_one(method, seed, config, output)
            if record['status'] != 'ok':
                raise RuntimeError(record)
            relative = Path('runs') / method / f'seed-{seed}'
            reference = json.loads((baseline / relative / 'result.json').read_text())
            with np.load(baseline / relative / 'solutions.npz') as a, np.load(output / relative / 'solutions.npz') as b:
                drift = np.abs(a['objective_history'].astype(float) - b['objective_history']).max(axis=(1, 2))
                large = np.flatnonzero(drift > 1e-3)
                rows.append(dict(method=method, seed=seed,
                                 baseline_metrics=reference['metrics'], perturbed_metrics=record['metrics'],
                                 quality_differences={k: record['metrics'][k] - reference['metrics'][k] for k in reference['metrics']},
                                 final_x_max=float(np.abs(a['x'] - b['x']).max()),
                                 final_y_max=float(drift[-1]),
                                 first_step_above_1e3=int(large[0] + 1) if len(large) else None))
    finally:
        VLMOP1._evaluate_torch = original
    write_json(destination / 'comparison.json', dict(cases=rows,
        interpretation='A positive response establishes sensitivity to the stated controlled arithmetic intervention only. It does not identify the upstream hardware, compiler, library or source difference. No probe run is included in the benchmark aggregate.'))
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
