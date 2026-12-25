"""CPU MultiMNIST training, independent evaluation and portable inference bundle.

Supply a provenance-checked local data file; this example never downloads data.
The CLI defaults to a training-side validation split. The Python function
retains its explicit legacy test-split default for compatibility. A short run validates the workflow,
not the accuracy of a published method or the formal benchmark protocol.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from libmoon.model.multimnist_predictor import MultiMNISTPredictor
from libmoon.solver.gradient.methods.base_solver import AggCore
from libmoon.solver.gradient.methods.core.core_mtl import GradBaseMTLSolver
from libmoon.solver.gradient.methods.core.core_solver import MGDAUBCore


def run_workflow(data_root, output_dir, *, method='ls', architecture='pmtl_2019',
                 epochs=1, batch_size=256, seed=0, learning_rate=1e-3,
                 evaluation_split='test', val_size=0):
    """Run an explicit CPU development budget; refuse to overwrite an output directory."""
    if method not in ('ls', 'shared-mgda'):
        raise ValueError('method must be ls or shared-mgda')
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f'Output directory already exists: {output_dir}')
    random.seed(seed)
    np.random.seed(seed)
    prefs = torch.tensor([[0.5, 0.5]], dtype=torch.float32)
    core = AggCore(prefs, agg_name='ls') if method == 'ls' else MGDAUBCore()
    solver = GradBaseMTLSolver(
        'mnist', batch_size, learning_rate, epochs, core, prefs, device='cpu',
        data_root=data_root, val_size=val_size, architecture=architecture, seed=seed,
        evaluation_split=evaluation_split)
    source = Path(solver.dataset.path)
    digest = hashlib.sha256()
    with source.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    provenance = {'file_name': source.name, 'sha256': digest.hexdigest(),
                  'train_rows': len(solver.dataset), 'evaluation_rows': len(solver.test_loader.dataset),
                  'evaluation_split': evaluation_split, 'val_size': val_size,
                  'split': ('supplied_train_test_no_validation' if evaluation_split=='test' and val_size==0
                            else 'explicit_training_side_validation' if evaluation_split=='val' else 'explicit_supplied_test'),
                  'source_assertion': 'user_supplied_file; author provenance not inferred from shape'}
    start = time.perf_counter()
    training = solver.solve()
    train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    evaluation = solver.evaluate()['models'][0]
    evaluation_seconds = time.perf_counter() - start
    output_dir.mkdir(parents=True, exist_ok=False)
    bundle = solver.save_model(output_dir / 'bundle', metadata={'data_provenance': provenance})
    restored = MultiMNISTPredictor.load(bundle, device='cpu')
    reloaded = restored.evaluate(solver.test_loader)
    for key in evaluation:
        np.testing.assert_allclose(reloaded[key], evaluation[key], rtol=1e-6, atol=1e-7)
    result = {'status': 'engineering_workflow_completed', 'device': 'cpu',
              'torch_version': str(torch.__version__), 'seed': seed,
              'architecture': architecture, 'method_identity': restored.metadata['method_identity'],
              'model_selection': 'fixed_final_epoch', 'data_provenance': provenance,
              'training': {'epochs_completed': training['epochs_completed'],
                           'updates': training['updates'],
                           'loss_history': [row.tolist() for row in training['loss_history']]},
              'evaluation': evaluation, 'reloaded_evaluation': reloaded,
              'reload_matches': True, 'train_seconds': train_seconds,
              'evaluation_seconds': evaluation_seconds, 'bundle': 'bundle',
              'training_resume_supported': False}
    (output_dir / 'result.json').write_text(
        json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True,
                        help='Local NPZ file or data directory; legacy pickle only from a trusted source')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--method', choices=['ls', 'shared-mgda'], default='ls')
    parser.add_argument('--architecture', choices=['legacy', 'pmtl_2019'], default='pmtl_2019')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--evaluation-split', choices=['val', 'test'], default='val')
    parser.add_argument('--val-size', type=float, default=.1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = run_workflow(args.data_root, args.output_dir, method=args.method,
                          architecture=args.architecture, epochs=args.epochs,
                          batch_size=args.batch_size, seed=args.seed,
                          learning_rate=args.learning_rate,evaluation_split=args.evaluation_split,
                          val_size=args.val_size)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
