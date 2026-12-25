"""Shard complete, independent image training runs over four local GPUs."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import IMAGE_METHODS, IMAGES, SEEDS
from .report import summarize


def assignments():
    # Alternating tasks balance longer gradient-based runs across the four cards.
    batches = [(task, seed, method) for method in IMAGE_METHODS for seed in SEEDS for task in IMAGES]
    return [batches[i::4] for i in range(4)]


def worker(rank, data, output):
    import torch
    from .run import run

    torch.cuda.set_device(rank)
    for task in IMAGES:
        jobs = [(s, m) for t, s, m in assignments()[rank] if t == task]
        if jobs:
            run(task, data, output / str(rank), device="cuda", jobs=jobs)


def merge(output):
    for task in IMAGES:
        records = []
        for rank, jobs in enumerate(assignments()):
            expected = [(s, m) for t, s, m in jobs if t == task]
            if not expected:
                continue
            p = output / str(rank) / f"{task}.json"
            shard = json.loads(p.read_text(encoding="utf-8"))
            rows = shard.pop("runs")
            if [(r["seed"], r["method"]) for r in rows] != expected:
                raise ValueError("Shard contents do not match the assignment")
            if records and records[0] != shard:
                raise ValueError("Inconsistent training configuration")
            records.append(shard)
            if len(records) == 1:
                runs = []
            runs.extend(rows)
        runs.sort(key=lambda x: (x["seed"], IMAGE_METHODS.index(x["method"])))
        full = dict(**records[0], runs=runs)
        summarize(full)
        path = output / f"{task}.json"
        path.write_text(json.dumps(full, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
        print(task, len(runs), "verified runs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rank", type=int, choices=range(4))
    args = parser.parse_args()
    if args.rank is not None:
        worker(args.rank, args.data, args.output)
    else:
        processes = [subprocess.Popen([sys.executable, "-Bu", "-m", "scripts.mtl_results.four_gpu",
                                       *sys.argv[1:], "--rank", str(i)]) for i in range(4)]
        codes = [p.wait() for p in processes]
        print("Worker exits", codes, flush=True)
        if any(codes):
            raise SystemExit(1)
        merge(args.output)
