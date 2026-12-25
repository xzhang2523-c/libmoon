"""Reproduce the pooled sigma validation and the matched PMGDA experiment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from . import (CANDIDATES, COUNT, EXTRA_UPDATES, LOWER_SIGMAS, SEEDS, TASKS, UPDATES,
               VALIDATION_SEEDS, VALIDATION_UPDATES)


def assignments(stage, workers, candidates=CANDIDATES):
    if stage == "tune":
        jobs = [(task, i, seed, s) for task in TASKS for seed in VALIDATION_SEEDS
                for i in range(COUNT) for s in candidates]
    else:
        jobs = [(task, i, seed, None) for task in TASKS for i in range(COUNT) for seed in SEEDS]
    return [jobs[k::workers] for k in range(workers)]


def validation_summary(root):
    from .pmgda import select
    rows = []
    for task, i, seed, sigma in assignments("tune", 1)[0]:
        f = root / "tune" / str(sigma) / f"{task}-{i}-{seed}.json"
        record = json.loads(f.read_text(encoding="utf-8"))
        if (record["sigma"] != sigma or record["environment"] != f"MO-{task}-v2"
                or record["ray"] != i or record["seed"] != seed or record["method"] != "pmgda"):
            raise ValueError(f"Unexpected tuning record {f}")
        row = {k: record[k] for k in ("weights", "steps", "evaluations", "ray", "seed", "sigma")}
        rows.append(dict(task=task, **row))
    winner, scores = select(rows)
    return dict(sigma=winner, scores=scores, validation=rows)


def worker(args):
    import torch
    from .train import train
    torch.set_num_threads(1)
    device = "cpu" if args.cpu else "cuda"
    if not args.cpu:
        torch.cuda.set_device(0)
    grid = LOWER_SIGMAS if args.extend else CANDIDATES
    for task, ray, seed, candidate in assignments(args.stage, args.workers, grid)[args.rank]:
        if args.stage == "tune":
            out = args.root / "tune" / str(candidate)
            out.mkdir(parents=True, exist_ok=True)
            train((task, ray, seed, VALIDATION_UPDATES, out), method="pmgda",
                  sigma=candidate, device=device)
        else:
            initial = args.root / "initial" / args.method
            final = args.root / "continued" / args.method
            final.mkdir(parents=True, exist_ok=True)
            if args.stage == "fit":
                initial.mkdir(parents=True, exist_ok=True)
                train((task, ray, seed, UPDATES, initial), method=args.method,
                      sigma=args.sigma, device=device)
            train((task, ray, seed, EXTRA_UPDATES, final), method=args.method,
                  initial=initial, device=device, sigma=args.sigma)
        print("DONE", args.stage, task, ray, seed, candidate, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["tune", "fit", "continue"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--method", choices=["pmgda", "ls", "mtche"], default="pmgda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--extend", action="store_true",
                        help="Add the lower sigma grid to an existing Figure 2 sweep")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--rank", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.workers < 1 or (args.stage == "tune" and args.method != "pmgda"):
        parser.error("Invalid worker count or tuning method")
    args.sigma = None
    if args.method == "pmgda" and args.stage != "tune":
        args.sigma = json.loads((args.root / "validation.json").read_text())["sigma"]
    if args.rank is not None:
        return worker(args)
    cards = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    if not args.cpu and (len(cards) != 4 or len(set(cards)) != 4):
        parser.error("Expected four GPUs or --cpu")
    target = args.root / ("tune" if args.stage == "tune" else f"continued/{args.method}")
    if args.extend:
        if args.stage != "tune" or not target.is_dir():
            parser.error("--extend requires an existing tuning directory")
        for s in LOWER_SIGMAS:
            if (target / str(s)).exists():
                parser.error(f"Tuning directory already exists for {s}")
    else:
        target.mkdir(parents=True, exist_ok=False)
    if args.stage == "fit" and (args.root / "initial" / args.method).exists():
        parser.error("Initial policies already exist")
    processes = []
    for rank in range(args.workers):
        cmd = [sys.executable, "-Bu", "-m", "scripts.morl_results.four_gpu",
               *sys.argv[1:], "--rank", str(rank)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if args.cpu else cards[rank % 4])
        processes.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in processes]
    if any(codes):
        raise RuntimeError(f"Worker exit codes {codes}")
    if args.stage == "tune":
        result = validation_summary(args.root)
        (args.root / "validation.json").write_text(json.dumps(result, allow_nan=False))
        print("VALIDATION", result["sigma"], result["scores"], flush=True)


if __name__ == "__main__":
    main()
