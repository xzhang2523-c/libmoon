"""Compare DREAM and FedAvg on local, disjoint federated image splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy
import torch

from libmoon.problem.federated import FMOL_PROBLEMS
from libmoon.solver.federated import FederatedTrainer
from libmoon.util import get_problem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", type=str.upper, choices=FMOL_PROBLEMS, default="FMOL-MULTIMNIST")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=["exact", "step", "fedavg"], default="exact")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--clients", type=int)
    parser.add_argument("--local-steps", type=int)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--server-lr", type=float, default=1.)
    parser.add_argument("--partition", choices=["iid", "dirichlet"])
    parser.add_argument("--alpha", type=float, default=0.2)
    args = parser.parse_args()
    if args.rounds < 1 or args.out.exists():
        parser.error("Use a positive number of rounds and a new output path")
    torch.set_num_threads(1)
    p = get_problem(args.problem, seed=args.seed, clients=args.clients,
                    partition=args.partition, alpha=args.alpha)
    train = p.load_data(args.data_root)
    test = p.load_data(args.data_root, "test")
    fixed = [0.1, 0.3, 0.6] if args.method == "fedavg" and p.n_obj == 3 else None
    runner = FederatedTrainer(p, train, method=args.method, local_steps=args.local_steps,
                              batch_size=args.batch_size, server_lr=args.server_lr, weights=fixed)
    result = {
        "problem": p.problem_name, "method": args.method, "seed": p.seed,
        "train": len(train), "test": len(test), "classes": p.classes,
        "clients": p.clients, "client_sizes": [len(ids) for ids in runner.indices],
        "partition": p.mode, "alpha": p.alpha if p.mode == "dirichlet" else None,
        "rounds": args.rounds, "local_steps": runner.steps, "batch_size": runner.batch_size,
        "local_lr": runner.local_lr, "server_lr": runner.server_lr,
        "torch": str(torch.__version__), "numpy": np.__version__, "scipy": scipy.__version__,
        "device": "cpu", "history": [],
    }
    if args.method != "fedavg":
        result.update(gamma=runner.gamma, rho=runner.rho, correction="identity")
        if args.method == "step":
            result["weight_lr"] = runner.weight_lr
    for t in range(args.rounds + 1):
        if t:
            runner.step()
        metrics = p.evaluate(runner.model, test)
        row = dict(round=t, weights=runner.weights.tolist(), **metrics)
        result["history"].append(row)
        print(p.problem_name, args.method, t, "test accuracy", row["accuracy"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as fp:
        json.dump(result, fp, indent=2, allow_nan=False)
        fp.write("\n")


if __name__ == "__main__":
    main()
