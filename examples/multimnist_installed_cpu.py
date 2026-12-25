"""CPU installed-library check: existing-model inference or a bounded resume round trip.

Run this standalone file from outside the source checkout after installing the
matching wheel. Data and an optional trained inference bundle are local inputs;
the script downloads nothing. Roundtrip phases use a small prefix of the supplied
training split and evaluate only the explicitly supplied development split.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import libmoon
from libmoon.model.multimnist_predictor import MultiMNISTPredictor, save_multimnist_bundle
from libmoon.model.multimnist_training import MultiMNISTTrainer
from libmoon.util.mtl import get_dataset


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def same(first, second):
    if isinstance(first, torch.Tensor):
        return isinstance(second, torch.Tensor) and torch.equal(first, second)
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(same(first[k], second[k]) for k in first)
    if isinstance(first, (tuple, list)):
        return type(first) is type(second) and len(first) == len(second) and all(
            same(a, b) for a, b in zip(first, second))
    return first == second


def run(args):
    # A CPU-only Torch distribution also makes accidental CUDA initialization
    # impossible in the demonstrated environment. The API always requests CPU.
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    result = dict(phase=args.phase, python=sys.executable, cwd=str(Path.cwd()),
                  libmoon_file=libmoon.__file__, torch_version=str(torch.__version__),
                  torch_cuda_compiled=torch.version.cuda, device='cpu',
                  data_sha256=digest(args.data_root))
    if args.phase == 'infer':
        if args.bundle is None:
            raise ValueError('--bundle is required for infer')
        test = get_dataset('mnist', type=args.evaluation_split, data_root=args.data_root,
                           val_size=args.val_size if args.evaluation_split=='val' else 0)
        predictor = MultiMNISTPredictor.load(args.bundle, device='cpu')
        logits = predictor.predict(test.X, batch_size=256)
        metrics = predictor.evaluate(DataLoader(test, batch_size=256, shuffle=False))
        np.savez_compressed(output / 'predictions.npz', **logits)
        result.update(metrics=metrics, bundle=str(args.bundle), optimizer_steps=0,
                      weights_sha256=digest(Path(args.bundle) / 'weights.pt'))
    else:
        if not 1 <= args.train_rows <= 1024:
            raise ValueError('roundtrip --train-rows must be in [1,1024]')
        if args.eval_rows < 1:
            raise ValueError('--eval-rows must be positive')
        train = get_dataset('mnist', data_root=args.data_root,
                            val_size=args.val_size if args.evaluation_split=='val' else 0)
        if len(train) < args.train_rows:
            raise ValueError('Requested prefix exceeds supplied training rows')
        small = Subset(train, range(args.train_rows))
        trainer = MultiMNISTTrainer(args.method, args.seed, device='cpu',
                                    batch_size=args.batch_size)
        context = dict(data_sha256=result['data_sha256'], rows=list(range(args.train_rows)),
                       purpose='bounded_installed_cpu_roundtrip',evaluation_split=args.evaluation_split,
                       val_size=args.val_size if args.evaluation_split=='val' else 0)
        if args.phase == 'train':
            initial = {k: v.detach().clone() for k, v in trainer.model.state_dict().items()}
            torch.save(initial, output / 'initial.pt')
            epoch1 = trainer.train_epoch(small)
            trainer.save_checkpoint(output / 'epoch1.pt', context=context)
            epoch2 = trainer.train_epoch(small)
            trainer.save_checkpoint(output / 'control_epoch2.pt', context=context)
            result.update(epoch1=epoch1, epoch2=epoch2, optimizer_steps=trainer.global_updates,
                          context=context, scope='CPU engineering prefix, not a benchmark result')
        else:
            if args.previous is None:
                raise ValueError('--previous is required for resume')
            previous = Path(args.previous)
            restored = trainer.load_checkpoint(previous / 'epoch1.pt', expected_context=context)
            epoch2 = trainer.train_epoch(small)
            trainer.save_checkpoint(output / 'resumed_epoch2.pt', context=context)
            control = torch.load(previous / 'control_epoch2.pt', map_location='cpu', weights_only=True)
            resumed = torch.load(output / 'resumed_epoch2.pt', map_location='cpu', weights_only=True)
            exact = same(control, resumed)
            if not exact:
                raise AssertionError('Continuous and fresh-process resumed state differs')
            bundle = save_multimnist_bundle(trainer.model, output / 'bundle', metadata={
                'method_identity': trainer.method, 'data_provenance': context})
            predictor = MultiMNISTPredictor.load(bundle, device='cpu')
            dev = get_dataset('mnist', type=args.evaluation_split, data_root=args.data_root,
                              val_size=args.val_size if args.evaluation_split=='val' else 0)
            dev = Subset(dev, range(min(args.eval_rows, len(dev))))
            loader = DataLoader(dev, batch_size=8, shuffle=False)
            from libmoon.model.multimnist_predictor import evaluate_multimnist
            metrics = evaluate_multimnist(trainer.model, loader)
            reloaded = predictor.evaluate(loader)
            if metrics != reloaded:
                raise AssertionError('Inference bundle metrics differ')
            result.update(restored=restored, epoch2=epoch2, optimizer_steps_this_process=epoch2['updates'],
                          full_training_state_bitwise_equal=exact, metrics=metrics,
                          reloaded_metrics=reloaded, reload_metrics_exact=True,
                          context=context, scope='CPU engineering prefix; explicit evaluation split',
                          evaluation_split=args.evaluation_split)
    origins = {name: module.__file__ for name, module in sys.modules.items()
               if (name == 'libmoon' or name.startswith('libmoon.'))
               and getattr(module, '__file__', None)}
    result.update(status='passed', imported_libmoon_modules=origins)
    (output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n',
                                      encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['infer', 'train', 'resume'], required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--evaluation-split',choices=['val','test'],default='val')
    parser.add_argument('--val-size',type=float,default=.1)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--previous', type=Path)
    parser.add_argument('--method', choices=['ls', 'shared-mgda', 'pcgrad', 'famo'], default='ls')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--train-rows', type=int, default=17)
    parser.add_argument('--eval-rows', type=int, default=33)
    parser.add_argument('--batch-size', type=int, default=8)
    result = run(parser.parse_args())
    print(json.dumps({k: v for k, v in result.items() if k != 'imported_libmoon_modules'}, indent=2))


if __name__ == '__main__':
    main()
