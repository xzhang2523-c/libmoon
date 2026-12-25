"""Reproducible CPU benchmark of the repository's gradient and PSL methods.

Run from the checkout: python scripts/benchmark_vlmop1.py --output reports/vlmop1-integrated
Each method runs in a separate process; failures are preserved, never scored as zero.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == '__main__':
    # Only the dedicated CLI worker chooses a CPU-only process. Importing the
    # benchmark helpers must not hide GPUs from the user's application.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
os.environ.setdefault('MPLBACKEND', 'Agg')
_mpl_cache = tempfile.TemporaryDirectory(prefix='libmoon-benchmark-mpl-')
os.environ['MPLCONFIGDIR'] = _mpl_cache.name

import numpy as np
from scipy.spatial import cKDTree
import torch
from pymoo.indicators.hv import HV
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

SCALARS = ('ls', 'tche', 'mtche', 'stche', 'smtche', 'pbi', 'cosmos', 'aasf', 'pnorm', 'invagg')
CORES = ('epo', 'mgdaub', 'pmgda', 'pmtl', 'moosvgd', 'gradhv', 'random', 'umod')
METHODS = tuple('grad_' + name for name in CORES) + tuple('grad_' + name for name in SCALARS) + tuple('psl_' + name for name in (*SCALARS, 'epo', 'pmgda'))
LABELS = {'mgdaub': 'MGDA-UB', 'moosvgd': 'MOO-SVGD', 'gradhv': 'GradHV',
          'ls': 'LS', 'tche': 'Tche', 'mtche': 'mTche', 'stche': 'SmoothTche',
          'smtche': 'Smooth-mTche', 'pnorm': 'pNorm', 'invagg': 'InvAgg',
          'random': 'Random'}


def method_label(method):
    family, name = method.split('_', 1)
    label = LABELS.get(name, name.upper())
    return ('PSL-' if family == 'psl' else 'Agg-' if name in SCALARS else '') + label


def analytic_front(count=2001):
    t = np.linspace(0, 1, count, dtype=np.float64)
    return np.column_stack(((1 - t) ** 2, t ** 2))


def pareto_set_distance(x):
    """Exact Euclidean distance to x=(2t-1)/sqrt(d) * 1, t in [0,1]."""
    x = np.asarray(x, dtype=np.float64)
    scalar = np.clip(x.mean(axis=1), -1 / np.sqrt(x.shape[1]), 1 / np.sqrt(x.shape[1]))
    return np.linalg.norm(x - scalar[:, None], axis=1)


def metrics(y, reference, ref_point):
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != 2 or not len(y) or not np.isfinite(y).all():
        raise FloatingPointError('Invalid/non-finite objective set')
    front = y[NonDominatedSorting().do(y, only_non_dominated_front=True)]
    front = np.unique(front, axis=0)
    return {
        'hv': float(HV(ref_point=np.asarray(ref_point)).do(y)),
        'igd': float(cKDTree(front).query(reference)[0].mean()),
        'gd': float(cKDTree(reference).query(y)[0].mean()),
        'nondominated_unique': int(len(front)),
    }


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def source_hashes():
    paths = sorted((ROOT / 'libmoon').rglob('*.py')) + [Path(__file__).resolve()]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def config_digest(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def make_gradient(method, problem, prefs, config, folder):
    from libmoon.solver.gradient.methods.base_solver import GradAggSolver
    from libmoon.solver.gradient.methods.epo_solver import EPOSolver
    from libmoon.solver.gradient.methods.mgda_solver import MGDAUBSolver
    from libmoon.solver.gradient.methods.pmgda_solver import PMGDASolver
    from libmoon.solver.gradient.methods.pmtl_solver import PMTLSolver
    from libmoon.solver.gradient.methods.moosvgd_solver import MOOSVGDSolver
    from libmoon.solver.gradient.methods.gradhv_solver import GradHVSolver
    from libmoon.solver.gradient.methods.random_solver import RandomSolver
    from libmoon.solver.gradient.methods.umod_solver import UMODSolver
    classes = dict(zip(CORES, (EPOSolver, MGDAUBSolver, PMGDASolver, PMTLSolver,
                              MOOSVGDSolver, GradHVSolver, RandomSolver, UMODSolver)))
    name = method.removeprefix('grad_')
    args = dict(problem=problem, prefs=prefs, n_epoch=config['steps'],
                step_size=config['gradient_lr'], tol=0, folder_name=str(folder))
    if name in SCALARS:
        solver = GradAggSolver(agg_name=name, **args)
    else:
        if name == 'gradhv':
            args['ref_point'] = config['hv_reference']
        if name == 'pmgda':
            # This benchmark's frozen update/cost contract is the original
            # Adam route, independently of the public directional default.
            args['update_rule'] = 'legacy_adam'
        solver = classes[name](**args)
    # This benchmark records completed updates; the public API also supports
    # the original pre-update diagnostic history used by older workflows.
    solver.history_timing = 'post_update'
    if name == 'umod':
        solver.pfl_train_epoch = config['umod_interval']
        solver.pfl_fit_epoch = config['umod_fit_steps']
        solver.pref_adjust_epoch = config['umod_adjust_steps']
    return solver


def run_one(method, seed, config, output):
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    dtype = torch.get_default_dtype()
    threads = torch.get_num_threads()
    try:
        return _run_one(method, seed, config, output)
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.set_default_dtype(dtype)
        torch.set_num_threads(threads)


def _run_one(method, seed, config, output):
    from libmoon.problem.synthetic.vlmop import VLMOP1
    from libmoon.solver.psl.core_psl import BasePSLSolver
    from libmoon.util.prefs import get_prefs
    from matplotlib import pyplot as plt

    seed_everything(seed)
    folder = output / 'runs' / method / f'seed-{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / 'result.json'
    fingerprint = config_digest(config)
    if result_path.exists():
        previous = json.loads(result_path.read_text(encoding='utf-8'))
        if previous.get('config_sha256') != fingerprint:
            raise ValueError(f'Refusing to mix protocols in {folder}; use a new output directory')
        print(f'RESUME {method} seed={seed}: {previous["status"]}', flush=True)
        return previous

    record = dict(method=method, label=method_label(method), family=method.split('_')[0],
                  seed=seed, config_sha256=fingerprint, status='running',
                  started_at=datetime.now(timezone.utc).isoformat())
    problem = VLMOP1(n_var=config['n_var'])
    prefs = get_prefs(config['solutions'], clip_eps=config['preference_epsilon'])
    reference = analytic_front(config['reference_points'])
    history = []
    checkpoints = set(range(config['checkpoint_interval'], config['steps'] + 1, config['checkpoint_interval'])) | {config['steps']}
    start = time.perf_counter()
    with (folder / 'solver.log').open('w', encoding='utf-8') as log, redirect_stdout(log), redirect_stderr(log):
        try:
            if method.startswith('grad_'):
                # Recreate the same uniform decision-space initialization for every method.
                x0 = torch.tensor(np.random.default_rng(seed).uniform(-1, 1, (config['solutions'], config['n_var'])), dtype=torch.float32)
                history.append(dict(step=0, **metrics(problem.evaluate(x0).numpy(), reference, config['hv_reference'])))
                solver = make_gradient(method, problem, prefs, config, folder)
                if method == 'grad_pmgda':
                    record['update_rule'] = solver.update_rule
                train_start = time.perf_counter()
                solved = solver.solve(x0)
                train_seconds = time.perf_counter() - train_start
                x, y = solved['x'], solved['y']
                core = solver.core_solver
                if hasattr(core, 'epo_lp_arr'):
                    record['diagnostics'] = {'epo_lp_fallbacks': sum(lp.fallback_count for lp in core.epo_lp_arr)}
                elif hasattr(core, 'diagnostics'):
                    record['diagnostics'] = dict(core.diagnostics)
                y_history = np.asarray(solved['y_history'])
                for step in sorted(checkpoints):
                    history.append(dict(step=step, **metrics(y_history[step - 1], reference, config['hv_reference'])))
                arrays = dict(x=x, y=y, x_initial=x0.numpy(), preferences=prefs.numpy(), objective_history=y_history)
                if method == 'grad_umod':
                    record['preference_updates'] = (config['steps'] - 1) // config['umod_interval']
            else:
                name = method.removeprefix('psl_')
                solver = BasePSLSolver(problem, batch_size=config['batch_size'], device='cpu',
                                       lr=config['psl_lr'], epoch=config['steps'],
                                       solver_name='agg_' + name if name in SCALARS else name)
                evaluation_seconds = 0.0

                def evaluate(step, model, loss=None):
                    nonlocal evaluation_seconds
                    if step != 0 and step not in checkpoints:
                        return
                    tick = time.perf_counter()
                    with torch.no_grad():
                        evaluated = problem.evaluate(model(prefs)).numpy()
                    history.append(dict(step=step, **metrics(evaluated, reference, config['hv_reference'])))
                    evaluation_seconds += time.perf_counter() - tick

                evaluate(0, solver.model)
                initial_evaluation_seconds = evaluation_seconds
                train_start = time.perf_counter()
                model, loss_history = solver.solve(callback=evaluate)
                record['diagnostics'] = dict(solver.diagnostics)
                train_seconds = time.perf_counter() - train_start - (evaluation_seconds - initial_evaluation_seconds)
                with torch.no_grad():
                    x = model(prefs).numpy()
                    y = problem.evaluate(x)
                arrays = dict(x=x, y=y, preferences=prefs.numpy(), training_loss=np.asarray(loss_history))
                record['model_parameters'] = sum(p.numel() for p in model.parameters())
            if not np.isfinite(x).all() or (x < -1.00001).any() or (x > 1.00001).any():
                raise FloatingPointError('Non-finite or infeasible decision set')
            np.testing.assert_allclose(y, problem.evaluate(x), rtol=1e-5, atol=1e-6)
            final_metrics = metrics(y, reference, config['hv_reference'])
            final_metrics['ps_distance'] = float(pareto_set_distance(x).mean())
            record.update(status='ok', metrics=final_metrics, train_seconds=train_seconds,
                          history=history, completed_steps=config['steps'])
            np.savez_compressed(folder / 'solutions.npz', **arrays)
        except Exception as exc:
            record.update(status='failed', error_type=type(exc).__name__, error=str(exc), history=history)
            traceback.print_exc()
        finally:
            plt.close('all')
            record['total_seconds'] = time.perf_counter() - start
            record['finished_at'] = datetime.now(timezone.utc).isoformat()
    write_json(result_path, record)
    print(f'{method} seed={seed}: {record["status"]} ({record["total_seconds"]:.1f}s)', flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/vlmop1-integrated')
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--solutions', type=int, default=32)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--n-var', type=int, default=10)
    parser.add_argument('--gradient-lr', type=float, default=0.01)
    parser.add_argument('--psl-lr', type=float, default=0.001)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--checkpoint-interval', type=int, default=50)
    parser.add_argument('--umod-interval', type=int, default=100)
    parser.add_argument('--umod-fit-steps', type=int, default=200)
    parser.add_argument('--umod-adjust-steps', type=int, default=200)
    parser.add_argument('--timeout', type=int, default=3600, help='Seconds allowed for all seeds of one method')
    parser.add_argument('--worker-method', choices=METHODS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output.resolve()
    config_path = output / 'config.json'
    if args.worker_method:
        config = json.loads(config_path.read_text(encoding='utf-8'))
        failed = sum(run_one(args.worker_method, seed, config, output)['status'] != 'ok' for seed in config['seeds'])
        return int(failed > 0)
    for name in ('steps', 'solutions', 'batch_size', 'n_var', 'workers', 'checkpoint_interval',
                 'umod_interval', 'umod_fit_steps', 'umod_adjust_steps', 'timeout'):
        if getattr(args, name) < 1:
            parser.error(f'{name} must be positive')
    if args.solutions < 2:
        parser.error('At least two solutions are required')
    config = {name: getattr(args, name) for name in ('methods', 'seeds', 'steps', 'solutions', 'batch_size',
              'n_var', 'gradient_lr', 'psl_lr', 'workers', 'checkpoint_interval', 'umod_interval',
              'umod_fit_steps', 'umod_adjust_steps', 'timeout')}
    config.update(problem='VLMOP1', protocol_version=2, implementation='integrated-20260923',
                  history_timing='post_update', lp_failure_policy='raise', preference_epsilon=0.001,
                  reference_points=2001, hv_reference=[1.1, 1.1], source_sha256=source_hashes())
    if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8')) != config:
        parser.error('Output directory belongs to another protocol/source version; choose a new output')
    write_json(config_path, config)
    env_path = output / 'environment.json'
    if not env_path.exists():
        packages = ('torch', 'numpy', 'scipy', 'pymoo', 'cvxpy', 'cvxopt', 'matplotlib')
        write_json(env_path, dict(python=sys.version, platform=platform.platform(), processor=platform.processor(),
                    torch_threads=1, execution='CPU; concurrent methods share this host',
                    versions={p: importlib.metadata.version(p) for p in packages},
                    git_base_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                    source_is_modified=bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip())))
        with (output / 'environment.txt').open('w', encoding='utf-8') as stream:
            subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=stream, check=True)
    np.savetxt(output / 'reference_front.csv', analytic_front(config['reference_points']), delimiter=',', header='f1,f2', comments='')

    def launch(method):
        with (output / f'{method}.log').open('a', encoding='utf-8') as log:
            try:
                proc = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), '--worker-method', method,
                                       '--output', str(output)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                      timeout=args.timeout, check=False)
                return method, proc.returncode
            except subprocess.TimeoutExpired:
                log.write('\nMETHOD TIMEOUT\n')
                for seed in config['seeds']:
                    path = output / 'runs' / method / f'seed-{seed}' / 'result.json'
                    if not path.exists():
                        write_json(path, dict(method=method, label=method_label(method), seed=seed, family=method.split('_')[0],
                                              status='failed', error_type='Timeout', error='Method process exceeded timeout',
                                              config_sha256=config_digest(config)))
                return method, 124

    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(launch, method) for method in args.methods]
        for future in as_completed(futures):
            method, code = future.result()
            failed += code != 0
            print(f'COMPLETE {method}: exit={code}', flush=True)
    print(f'Completed {len(args.methods)} methods; {failed} method processes reported failures. See raw results.', flush=True)
    return int(failed > 0)


if __name__ == '__main__':
    raise SystemExit(main())
