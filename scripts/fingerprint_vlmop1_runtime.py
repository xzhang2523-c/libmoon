"""Small CPU numerical fingerprint for comparing VLMOP1 execution hosts.

No datasets, training, network calls or solver changes. Uses the benchmark's
single-thread float32 convention and saves objective/Jacobian fingerprints.
"""
from __future__ import annotations
import argparse
from contextlib import redirect_stdout
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import sys

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np
import torch


def fingerprint(value):
    value = np.asarray(value, dtype='<f4')
    return dict(shape=list(value.shape), dtype='float32 little-endian',
                sha256=hashlib.sha256(value.tobytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    records, arrays = [], {}
    for seed in (0, 1):
        initial = np.random.default_rng(seed).uniform(-1, 1, (32, 10)).astype(np.float32)
        row = dict(seed=seed, initial=fingerprint(initial))
        for variant in ('norm-squared', 'sum-squared'):
            x = torch.tensor(initial, requires_grad=True)
            terms = [x - 1 / np.sqrt(10), x + 1 / np.sqrt(10)]
            y = torch.stack([(torch.norm(t, dim=1) ** 2 if variant == 'norm-squared'
                              else (t ** 2).sum(dim=1)) / 4 for t in terms], dim=1)
            jacobian = torch.stack([torch.autograd.grad(y[:, i].sum(), x, retain_graph=True)[0]
                                    for i in range(2)], dim=1)
            for name, tensor in [('objectives', y), ('jacobian', jacobian)]:
                key = f'seed{seed}_{variant}_{name}'
                arrays[key] = tensor.detach().numpy()
                row[f'{variant}_{name}'] = fingerprint(arrays[key])
        records.append(row)
    info = io.StringIO()
    with redirect_stdout(info):
        np.show_config()
    result = dict(python=sys.version, platform=platform.platform(), processor=platform.processor(),
                  torch_cpu_capability=torch.backends.cpu.get_cpu_capability(),
                  torch_build=torch.__config__.show(), numpy_build=info.getvalue(),
                  versions={name: importlib.metadata.version(name) for name in ('torch', 'numpy', 'scipy', 'cvxopt', 'cvxpy')},
                  runtime_controls={key: os.environ.get(key) for key in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR',
                                    'MKL_ENABLE_INSTRUCTIONS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
                  records=records,
                  note='CPU-only arithmetic fingerprint; differences can localize a numerical path, but do not by themselves establish why full optimization trajectories differ.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    np.savez_compressed(args.output.with_suffix('.npz'), **arrays)
    print(f'Saved {args.output} and {args.output.with_suffix(".npz")}')


if __name__ == '__main__':
    main()
