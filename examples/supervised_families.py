"""Local training-side MultiFashion/RF1 workflow; no automatic data download."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from libmoon.model.multimnist_training import MultiMNISTTrainer
from libmoon.model.multimnist_predictor import evaluate_multimnist, save_multimnist_bundle
from libmoon.model.riverflow import RiverFlowTrainer, evaluate_regression, save_riverflow_bundle
from libmoon.problem.mtl.loaders.supervised_families import (
    load_multifashion_training, MultiFashionRows, load_rf1_training)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=['multifashion', 'rf1'], required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--method', choices=['ls', 'mgda', 'pcgrad', 'famo', 'fairgrad', 'cagrad', 'nashmtl', 'sdmgrad'], default='ls')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--train-rows', type=int, default=1024)
    parser.add_argument('--validation-rows', type=int, default=256)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    if min(args.epochs, args.train_rows, args.validation_rows) < 1:
        parser.error('Epoch and development row counts must be positive')
    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    if args.family == 'multifashion':
        x, y, identity = load_multifashion_training(args.data)
        if args.train_rows + args.validation_rows > len(x):
            parser.error('Development rows exceed source training rows')
        indices = rng.permutation(len(x))[:args.train_rows + args.validation_rows]
        training = MultiFashionRows(x[indices[:args.train_rows]], y[indices[:args.train_rows]], source_indices=indices[:args.train_rows])
        validation = MultiFashionRows(x[indices[args.train_rows:]], y[indices[args.train_rows:]], source_indices=indices[args.train_rows:])
        trainer = MultiMNISTTrainer(args.method, args.seed, device='cuda:0' if args.device == 'cuda' else 'cpu')
    else:
        rows = load_rf1_training(args.data)
        identity = rows.metadata
        if args.train_rows + args.validation_rows > len(rows):
            parser.error('Development rows exceed source training rows')
        indices = rng.permutation(len(rows))[:args.train_rows + args.validation_rows]
        training, validation = rows.subset(indices[:args.train_rows]), rows.subset(indices[args.train_rows:])
        trainer = RiverFlowTrainer(args.method, args.seed, device=args.device)
    context = dict(family=args.family, identity=identity, seed=args.seed, train_rows=args.train_rows,
                   validation_rows=args.validation_rows, development_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.resume:
        trainer.load_checkpoint(args.resume, expected_context=context)
    epochs = []
    # --epochs specifies additional complete epochs when --resume is supplied.
    for _ in range(args.epochs):
        epochs.append(trainer.train_epoch(training))
        trainer.save_checkpoint(args.output / f'epoch{trainer.completed_epochs}.pt', context=context)
    if args.family == 'multifashion':
        evaluation = evaluate_multimnist(trainer.model, DataLoader(validation, batch_size=256, shuffle=False))
        save_multimnist_bundle(trainer.model, args.output / 'bundle', metadata=context)
    else:
        evaluation = evaluate_regression(trainer.model, validation)
        save_riverflow_bundle(trainer.model, args.output / 'bundle', metadata=context)
    report = dict(context=context, epochs=epochs, evaluation=evaluation, official_test_evaluated=False)
    (args.output / 'RESULT.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(evaluation, indent=2))


if __name__ == '__main__':
    main()
