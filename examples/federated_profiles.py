"""Train one of five preference models and score each client's held-out rows."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from libmoon.problem.federated import FMOL_PROBLEMS
from libmoon.solver.federated import FederatedTrainer
from libmoon.util import get_problem


def preferences(tasks):
    if tasks == 2:
        return [[v / 10, (10 - v) / 10] for v in (9, 7, 5, 3, 1)]
    if tasks == 3:
        return [[.8, .1, .1], [.1, .8, .1], [.1, .1, .8], [.45, .45, .1], [1/3] * 3]
    # Five consecutive blocks of eight CelebA attributes in annotation order.
    return [[.1 if task // 8 == block else .2 / 32 for task in range(40)] for block in range(5)]


def holdout(indices):
    train, validation = [], []
    for rows in indices:
        if len(rows) < 2:
            raise ValueError("Every client needs two or more rows. Reduce clients or increase alpha.")
        n = max(1, len(rows) // 5)
        train.append(rows[:-n])
        validation.append(rows[-n:])
    return train, validation


def run(p, dataset, solution, rounds, steps, method, server_lr=1.):
    pref = preferences(p.n_obj)[solution - 1]
    options = ({"weights": pref} if method == "fedavg" else
               {"correction": np.diag(p.n_obj * np.array(pref))})
    runner = FederatedTrainer(p, dataset, method=method, local_steps=steps,
                              server_lr=server_lr, **options)
    runner.indices, validation = holdout(runner.indices)
    for i in range(rounds):
        runner.step()
        if (i + 1) % 10 == 0:
            print(p.problem_name, solution, i + 1, flush=True)
    scores = [p.evaluate(runner.model, Subset(dataset, rows))["accuracy"] for rows in validation]
    return dict(problem=p.problem_name, method=method, seed=p.seed, clients=p.clients,
                partition=p.mode, alpha=p.alpha, rounds=rounds, local_steps=steps,
                batch_size=runner.batch_size, solution=solution, preference=pref, server_lr=server_lr,
                final_weights=runner.weights.tolist(), held_out=[len(ids) for ids in validation],
                accuracy=scores, torch=str(torch.__version__), numpy=np.__version__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=FMOL_PROBLEMS, default="FMOL-MULTIMNIST")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=["step", "exact", "fedavg"], default="step")
    parser.add_argument("--solution", type=int, choices=range(1, 6), help="Default runs all five")
    parser.add_argument("--clients", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--local-steps", type=int, default=2)
    parser.add_argument("--server-lr", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.2)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Expected a positive number of rounds")
    torch.set_num_threads(1)
    p = get_problem(args.problem, clients=args.clients, seed=args.seed, alpha=args.alpha)
    dataset = p.load_data(args.data_root)
    args.out.mkdir(parents=True, exist_ok=True)
    for solution in ([args.solution] if args.solution else range(1, 6)):
        path = args.out / f"{p.problem_name}-s{solution}.json"
        if path.exists():
            raise FileExistsError(path)
        record = run(p, dataset, solution, args.rounds, args.local_steps, args.method,
                     args.server_lr)
        with path.open("x", encoding="utf8") as fp:
            json.dump(record, fp, allow_nan=False)
            fp.write("\n")
        print(path.name, np.mean(record["accuracy"]), flush=True)


if __name__ == "__main__":
    main()
