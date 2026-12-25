"""Run the fixed recipes. No hyperparameter selection or checkpoint selection."""

import argparse
from itertools import product
from pathlib import Path

import torch
import torch.multiprocessing as mp

from .audit import export
from .train import DIGEST, METHODS, SEEDS, images, run


def image_worker(rank, workers, data_dir, dest):
    torch.set_num_threads(1)
    if workers:
        torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}" if workers else "cpu")
    jobs = list(product(DIGEST, SEEDS, METHODS))
    last = None
    for task, seed, method in jobs[rank :: max(1, workers)]:
        if task != last:
            dataset = images(data_dir, task, device)
            last = task
        run(task, method, seed, device, dataset, output=dest)
        print(task, method, seed, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Folder with the two ParetoMTL pickle files")
    parser.add_argument("--output", type=Path, default=Path("build/psl-training"))
    parser.add_argument("--gpus", type=int, default=1, help="Use 0 for CPU-only image training")
    parser.add_argument(
        "--vlmop1-only", action="store_true", help="Only train the 12 synthetic models on CPU"
    )
    args = parser.parse_args()
    if not args.vlmop1_only:
        if args.data is None or not all(
            (args.data / f"multi_{t}.pickle").is_file() for t in DIGEST
        ):
            parser.error("Pass --data with both image datasets")
        if not 0 <= args.gpus <= min(8, torch.cuda.device_count()):
            parser.error("Choose up to eight available GPUs or set --gpus 0")
    args.output.mkdir(parents=True, exist_ok=False)
    dest = args.output / "runs"
    torch.set_num_threads(1)
    for seed, method in product(SEEDS, METHODS):
        run("vlmop1", method, seed, torch.device("cpu"), output=dest)
        print("vlmop1", method, seed, flush=True)
    if args.vlmop1_only:
        return
    if args.gpus:
        mp.spawn(image_worker, args=(args.gpus, args.data, dest), nprocs=args.gpus)
    else:
        image_worker(0, 0, args.data, dest)
    from .report import render

    export(dest, args.output / "data")
    render(args.output / "data", args.output / "figures")


if __name__ == "__main__":
    main()
