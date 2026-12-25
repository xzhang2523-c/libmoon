"""Paired CPU/CUDA development pilot; identical environment, serial isolated workers.

This measures the public solvers, including their host transfers and LP calls.
It is a short-budget device study, not a convergence or algorithm ranking study.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import ctypes
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import traceback
import zipfile

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('MPLBACKEND', 'Agg')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import libmoon
from libmoon.problem.synthetic.vlmop import VLMOP1
from libmoon.solver.gradient.methods.base_solver import GradAggSolver
from libmoon.solver.gradient.methods.epo_solver import EPOSolver
from libmoon.solver.gradient.methods.pmgda_solver import PMGDASolver
from libmoon.solver.psl.core_psl import BasePSLSolver
from libmoon.util.prefs import get_prefs
from scripts.audit_vlmop1 import independent_metrics

METHODS = ('grad_ls', 'grad_epo', 'grad_pmgda', 'psl_ls')
SCALES = {'small': (32, 32), 'medium': (128, 256), 'large': (512, 2048)}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def sources():
    paths = list((ROOT / 'libmoon').rglob('*.py')) + list((ROOT / 'libmoon/config').rglob('*.json'))
    paths += [Path(__file__).resolve(), ROOT / 'scripts/audit_vlmop1.py', ROOT / 'scripts/report_devices.py']
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def process_memory():
    """OS process lifetime peak, including imports/warmup; not a solver-only peak."""
    if os.name == 'nt':
        class Counters(ctypes.Structure):
            _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong)] + [
                (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
                'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
        result = Counters()
        result.cb = ctypes.sizeof(result)
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.WinDLL('psapi', use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(result), result.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return dict(rss_bytes=result.WorkingSetSize, process_lifetime_peak_rss_bytes=result.PeakWorkingSetSize)
    return dict(rss_bytes=None, process_lifetime_peak_rss_bytes=None)


def seed_all(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


class DeviceProblem(VLMOP1):
    def __init__(self, n_var, device):
        super().__init__(n_var=n_var)
        self.expected_device = device
        self.observed_devices = set()

    def evaluate(self, x):
        if torch.is_tensor(x):
            self.observed_devices.add(x.device.type)
            if x.device.type != self.expected_device or x.dtype != torch.float32:
                raise RuntimeError(f'Wrong objective device/dtype: {x.device}, {x.dtype}')
        return super().evaluate(x)


def sync(device):
    if device == 'cuda':
        torch.cuda.synchronize()


def execute(method, scale, device, seed, config, steps):
    seed_all(seed, config['threads'])
    count, batch = config['scales'][scale]
    problem = DeviceProblem(config['n_var'], device)
    tick = time.perf_counter()
    workflow_start = tick
    if method == 'psl_ls':
        solver = BasePSLSolver(problem, batch_size=batch, device=device, lr=0.001,
                               epoch=steps, solver_name='agg_ls')
        initial = np.concatenate([p.detach().cpu().numpy().ravel() for p in solver.model.parameters()])
        prefs = get_prefs(config['psl_evaluation_points'], clip_eps=0.001).to(device)
    else:
        initial = np.random.default_rng(seed).uniform(-1, 1, (count, config['n_var'])).astype(np.float32)
        prefs = get_prefs(count, clip_eps=0.001).to(device)
        x0 = torch.from_numpy(initial.copy()).to(device)
        cls = {'grad_ls': GradAggSolver, 'grad_epo': EPOSolver, 'grad_pmgda': PMGDASolver}[method]
        kwargs = {'agg_name': 'ls'} if method == 'grad_ls' else {}
        solver = cls(problem, prefs, step_size=0.01, n_epoch=steps, tol=0,
                     record_history=False, hv_ref=[1.1, 1.1], **kwargs)
    sync(device)
    setup_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    if method == 'psl_ls':
        model, losses = solver.solve()
        sync(device)
        solve_seconds = time.perf_counter() - tick
        assert len(losses) == steps and np.isfinite(losses).all()
        with torch.no_grad():
            xt = model(prefs)
            yt = problem.evaluate(xt)
        x, y = xt.cpu().numpy(), yt.cpu().numpy()
        diagnostics = solver.diagnostics
    else:
        result = solver.solve(x0)
        sync(device)
        solve_seconds = time.perf_counter() - tick
        assert result['n_iter'] == steps and result['stop_reason'] == 'max_epochs'
        x, y = result['x'], result['y']
        losses = np.empty(0)
        core = solver.core_solver
        diagnostics = getattr(core, 'diagnostics', {})
        if hasattr(core, 'epo_lp_arr'):
            diagnostics = {'fallbacks': sum(p.fallback_count for p in core.epo_lp_arr),
                           'failures': sum(p.failure_count for p in core.epo_lp_arr)}
    assert problem.observed_devices == {device}
    sync(device)
    workflow_seconds = time.perf_counter() - workflow_start
    return dict(x=x, y=y, initial=initial, preferences=prefs.cpu().numpy(), losses=np.asarray(losses)), dict(
        setup_seconds=setup_seconds, solve_seconds=solve_seconds, workflow_seconds=workflow_seconds, completed_steps=steps,
        initial_sha256=array_hash(initial), observed_devices=sorted(problem.observed_devices),
        diagnostics=diagnostics)


def run_case(output, method, scale, seed, device, config):
    folder = output / 'runs' / method / scale / f'seed-{seed}' / device
    folder.mkdir(parents=True, exist_ok=True)
    record = dict(method=method, scale=scale, seed=seed, device=device,
                  config_sha256=digest(config), started_at=datetime.now(timezone.utc).isoformat())
    try:
        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('Explicit CUDA request unavailable; no CPU fallback')
        with (folder / 'solver.log').open('w', encoding='utf-8') as log, redirect_stdout(log), redirect_stderr(log):
            execute(method, scale, device, seed, config, config['warmup_steps'])
            gc.collect()
            if device == 'cuda':
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            before = process_memory()
            arrays, measurement = execute(method, scale, device, seed, config, config['steps'])
            # Capture memory before independent CPU metrics and serialization.
            memory = process_memory()
            memory['rss_before_measured_run_bytes'] = before['rss_bytes']
            memory['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated() if device == 'cuda' else None
            memory['cuda_peak_reserved_bytes'] = torch.cuda.max_memory_reserved() if device == 'cuda' else None
            x, y = arrays['x'], arrays['y']
            assert np.isfinite(x).all() and (np.abs(x) <= 1.00001).all()
            d = config['n_var']
            expected = np.column_stack((((x.astype(float) - 1 / np.sqrt(d)) ** 2).sum(1),
                                        ((x.astype(float) + 1 / np.sqrt(d)) ** 2).sum(1))) / 4
            np.testing.assert_allclose(y, expected, rtol=1e-5, atol=1e-6)
            metrics = independent_metrics(y, config['reference_points'], [1.1, 1.1])
            np.savez_compressed(folder / 'arrays.npz', **arrays)
            record.update(status='ok', **measurement, memory=memory, metrics=metrics)
    except Exception as exc:
        record.update(status='failed', error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
    record['finished_at'] = datetime.now(timezone.utc).isoformat()
    write_json(folder / 'result.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--warmup-steps', type=int, default=3)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--worker', nargs=4, metavar=('METHOD', 'SCALE', 'SEED', 'DEVICE'))
    args = parser.parse_args()
    output = args.output.resolve()
    if args.worker:
        config = json.loads((output / 'config.json').read_text(encoding='utf-8'))
        assert sources() == config['source_sha256'], 'Source changed before worker startup'
        method, scale, seed, device = args.worker
        record = run_case(output, method, scale, int(seed), device, config)
        return int(record['status'] != 'ok')
    if min(args.steps, args.warmup_steps, args.threads) < 1 or len(set(args.seeds)) != len(args.seeds) or not args.seeds:
        parser.error('Positive budgets and unique nonempty seeds required')
    assert Path(libmoon.__file__).resolve() == ROOT / 'libmoon/__init__.py'
    assert torch.cuda.is_available(), 'Paired experiment requires actual CUDA'
    packages = ('torch', 'numpy', 'scipy', 'pymoo', 'cvxpy', 'cvxopt', 'matplotlib')
    runtime = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                   imported_libmoon=libmoon.__file__, versions={p: importlib.metadata.version(p) for p in packages},
                   gpu=torch.cuda.get_device_name(0), gpu_memory=torch.cuda.get_device_properties(0).total_memory,
                   cuda_runtime=torch.version.cuda, cpu=platform.processor())
    config = dict(protocol='device-pilot-v1', methods=list(METHODS), scales={k:list(v) for k,v in SCALES.items()},
                  devices=['cpu', 'cuda'], seeds=args.seeds, steps=args.steps, warmup_steps=args.warmup_steps,
                  threads=args.threads, n_var=10, psl_evaluation_points=32, reference_points=2001,
                  gradient_history=False, deterministic=True, tf32=False, runtime=runtime, source_sha256=sources())
    path = output / 'config.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != config:
        raise ValueError('Existing output has a different protocol/runtime/source; use a new directory')
    write_json(path, config)
    if not (output / 'source.zip').exists():
        with zipfile.ZipFile(output / 'source.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
            for name in config['source_sha256']:
                archive.write(ROOT / name, name)
    failures = 0
    for mi, method in enumerate(METHODS):
        for si, scale in enumerate(SCALES):
            for index, seed in enumerate(args.seeds):
                devices = ['cpu', 'cuda'] if (mi + si + index) % 2 == 0 else ['cuda', 'cpu']
                for device in devices:
                    folder = output / 'runs' / method / scale / f'seed-{seed}' / device
                    result_path = folder / 'result.json'
                    if result_path.exists():
                        record = json.loads(result_path.read_text(encoding='utf-8'))
                        assert record['config_sha256'] == digest(config)
                    else:
                        folder.mkdir(parents=True, exist_ok=True)
                        with (folder / 'worker.log').open('w', encoding='utf-8') as log:
                            command = [sys.executable, '-u', str(Path(__file__).resolve()), '--output', str(output),
                                       '--worker', method, scale, str(seed), device]
                            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
                        if not result_path.exists():
                            raise RuntimeError(f'Worker ended without result: {folder}')
                        record = json.loads(result_path.read_text(encoding='utf-8'))
                    failures += record['status'] != 'ok'
                    print(f'{method} {scale} seed={seed} {device}: {record["status"]} '
                          f'{record.get("solve_seconds", 0):.3f}s', flush=True)
    assert sources() == config['source_sha256'], 'Source changed during experiment'
    return int(failures > 0)


if __name__ == '__main__':
    raise SystemExit(main())
