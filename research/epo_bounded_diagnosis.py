"""Replay saved EPO LPs with separate startup and solve deadlines.

Run from a checkout with numpy/cvxopt installed. This is a diagnostic harness,
not a product solver timeout. Every call runs in a disposable child process.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def worker(args):
    import numpy as np
    import cvxopt
    from cvxopt import matrix, glpk
    start = time.perf_counter()
    with np.load(args.input, allow_pickle=False) as data:
        c, a, b, e, t = [data[k].copy() for k in ('c', 'A', 'b', 'E', 'e')]
    original = (a.copy(), b.copy(), e.copy(), t.copy())
    if args.variant == 'scaled':
        for rows, rhs in ((a, b), (e, t)):
            scale = np.maximum(np.max(np.abs(rows), axis=1), np.abs(rhs))
            scale = np.where(scale > 0, scale, 1.)
            rows /= scale[:, None]
            rhs /= scale
        c /= float(np.max(np.abs(c))) or 1.
    matrices = [matrix(v) for v in (c, a, b, e, t)]
    options = {'msg_lev': 'GLP_MSG_OFF'}
    if args.variant == 'native_limit':
        options['tm_lim'] = 1000
    write(args.output / 'ready.json', {'cvxopt': cvxopt.__version__,
          'glpk_sha256': hashlib.sha256(Path(glpk.__file__).read_bytes()).hexdigest(),
          'prepare_after_import_seconds': time.perf_counter() - start,
          'options': options})
    # Parent starts its deadline before releasing this handshake.
    assert sys.stdin.readline().strip() == 'GO'
    start = time.perf_counter()
    result = {}
    try:
        status, x, *_ = glpk.lp(*matrices, options=options)
        result.update(status=status, solve_seconds=time.perf_counter() - start)
        if x is not None:
            x = np.asarray(x).ravel()
            result['solution'] = x.tolist()
            result['finite_solution'] = bool(np.isfinite(x).all())
            for label, rows, rhs in (('inequality', original[0], original[1]),
                                     ('equality', original[2], original[3])):
                scale = np.maximum(np.max(np.abs(rows), axis=1), np.abs(rhs))
                scale = np.where(scale > 0, scale, 1.)
                rows, rhs = rows / scale[:, None], rhs / scale
                residual = rows @ x - rhs
                violation = np.abs(residual) if label == 'equality' else np.maximum(residual, 0.)
                magnitude = np.maximum(1., np.maximum(np.abs(rows) @ np.abs(x), np.abs(rhs)))
                result[label + '_residual'] = float(np.max(violation / magnitude))
    except Exception as error:
        result.update(status='exception', error=repr(error), solve_seconds=time.perf_counter() - start)
    write(args.output / 'result.json', result)


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    records = []
    for device in ('cpu', 'cuda'):
        source = root / 'docs/validation/r2-native-lp-20261002' / f'epo-415-{device}-lp.npz'
        before = hashlib.sha256(source.read_bytes()).hexdigest()
        for variant in ('raw', 'native_limit', 'scaled'):
            folder = args.output / f'{device}-{variant}'
            folder.mkdir()
            command = [sys.executable, str(Path(__file__).resolve()), '--worker',
                       '--input', str(source), '--output', str(folder), '--variant', variant]
            record = {'reconstruction_device': device, 'variant': variant,
                      'input_sha256': before, 'solve_guard_seconds': args.limit}
            with (folder / 'process.log').open('w') as log:
                start = time.perf_counter()
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=log,
                                           stderr=subprocess.STDOUT, text=True)
                try:
                    while not (folder / 'ready.json').exists():
                        if process.poll() is not None:
                            raise RuntimeError(f'Worker exited before ready: {folder}')
                        if time.perf_counter() - start > 30:
                            raise RuntimeError('Startup deadline exceeded')
                        time.sleep(.02)
                    record['startup_seconds'] = time.perf_counter() - start
                    start = time.perf_counter()
                    process.stdin.write('GO\n')
                    process.stdin.flush()
                    try:
                        process.wait(timeout=args.limit)
                        record.update(json.loads((folder / 'result.json').read_text()))
                        record['exit_code'] = process.returncode
                    except subprocess.TimeoutExpired:
                        record['status'] = 'external_guard_timeout'
                    record['parent_elapsed_after_release'] = time.perf_counter() - start
                finally:
                    if process.poll() is None:
                        process.kill()
                    process.wait()
                    process.stdin.close()
            assert hashlib.sha256(source.read_bytes()).hexdigest() == before
            records.append(record)
            write(args.output / 'summary.json', {'records': records,
                  'scope': 'Saved reconstructed LP replay; native GLPK is CPU for both input variants. No training or historical result edits.'})
            print(device, variant, record['status'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=float, default=5.)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--input', type=Path)
    parser.add_argument('--variant', choices=('raw', 'native_limit', 'scaled'))
    args = parser.parse_args()
    if not 0 < args.limit <= 60:
        parser.error('--limit must be in (0, 60]')
    worker(args) if args.worker else main(args)
