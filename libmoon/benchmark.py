"""Paired synthetic development runs with immutable inputs and replayable evidence.

Run: python -m libmoon.benchmark --device cuda --output build/benchmarks/diagnostic
Replay: python -m libmoon.benchmark --verify build/benchmarks/diagnostic
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata, resources
import json
from pathlib import Path
import platform
import time
import traceback
import zipfile

import numpy as np
import torch
from pymoo.indicators.igd_plus import IGDPlus

from libmoon.metrics import compute_hv
from libmoon.util import get_problem


METHODS = ('ls', 'tche', 'mgda', 'epo', 'pmgda', 'svgd', 'most', 'spread')


def default_config():
    return json.loads(resources.files('libmoon').joinpath('config/synthetic_diagnostic.json').read_text())


def _json(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n'


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_config(config):
    if set(config) != set(default_config()):
        raise ValueError('Protocol keys must match the supported configuration schema')
    if config['schema_version'] != 1 or config['purpose'] != 'development_diagnostic' or config['dtype'] != 'float64':
        raise ValueError('This runner supports development_diagnostic schema 1 and float64 only')
    for key, minimum in [('particles', 2), ('epochs', 1), ('front_samples', 2)]:
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f'{key} must be an integer >= {minimum}')
    for key in ('preference_margin', 'initialization_margin'):
        if not 0 < config[key] < .5:
            raise ValueError(f'{key} must lie strictly between 0 and 0.5')
    if not np.isfinite(config['step_size']) or config['step_size'] <= 0:
        raise ValueError('step_size must be finite and positive')
    seeds = config['seeds']
    if not seeds or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('seeds must be unique nonnegative 32-bit integers')
    if not config['methods'] or any(method not in METHODS for method in config['methods']) or len(set(config['methods'])) != len(config['methods']):
        raise ValueError('methods must be a unique nonempty subset of supported methods')
    names = []
    for spec in config['problems']:
        if set(spec) != {'name', 'n_var', 'hv_ref'} or spec['name'] not in ('ZDT1', 'VLMOP2'):
            raise ValueError('Only explicit ZDT1 and VLMOP2 problem specifications are supported')
        if type(spec['n_var']) is not int or spec['n_var'] < 2:
            raise ValueError('n_var must be an integer >= 2')
        ref = np.asarray(spec['hv_ref'], dtype=float)
        if ref.shape != (2,) or not np.isfinite(ref).all() or (ref <= 1).any():
            raise ValueError('hv_ref must contain two finite values greater than 1')
        names.append(spec['name'])
    if not names or len(set(names)) != len(names):
        raise ValueError('problems must have unique names')


def reference_front(spec, samples):
    """Fixed analytic sampling rule, independent of observed runs."""
    if spec['name'] == 'ZDT1':
        t = np.linspace(0, 1, samples)
        return np.column_stack((t, 1 - np.sqrt(t)))
    n = spec['n_var']
    t = np.linspace(-1 / np.sqrt(n), 1 / np.sqrt(n), samples)
    return np.column_stack((1 - np.exp(-n * (t - 1 / np.sqrt(n))**2),
                            1 - np.exp(-n * (t + 1 / np.sqrt(n))**2)))


def initial_state(config, spec, seed):
    problem = get_problem(spec['name'], n_var=spec['n_var'])
    rng = np.random.default_rng(seed)
    unit = rng.uniform(config['initialization_margin'], 1 - config['initialization_margin'],
                       size=(config['particles'], spec['n_var']))
    x = problem.lbound + unit * (problem.ubound - problem.lbound)
    w = np.linspace(config['preference_margin'], 1 - config['preference_margin'], config['particles'])
    return x, np.column_stack((w, 1 - w))


def hv_2d(points, reference):
    """Independent exact 2D rectangle-union sweep, including dominated/duplicate points."""
    points, reference = np.asarray(points), np.asarray(reference)
    eligible = points[np.all(points < reference, axis=1)]
    height, area = reference[1], 0.
    for x, y in eligible[np.argsort(eligible[:, 0])]:
        if y < height:
            area += (reference[0] - x) * (height - y)
            height = y
    return float(area)


def metrics(points, front, ref):
    if not np.isfinite(points).all():
        raise ValueError('Nonfinite objective values cannot be scored')
    hv = compute_hv(points, ref_point=ref)
    np.testing.assert_allclose(hv, hv_2d(points, ref), rtol=1e-10, atol=1e-12)
    distances = np.linalg.norm(np.maximum(points[None, :, :] - front[:, None, :], 0), axis=2)
    igd = float(distances.min(axis=1).mean())
    np.testing.assert_allclose(igd, IGDPlus(front)(points), rtol=1e-10, atol=1e-12)
    return dict(hv=hv, igd_plus=igd, outside_reference=int(np.any(points >= ref, axis=1).sum()))


class RecordedProblem:
    """Capture every solver objective call, including prefixes of failed runs."""
    def __init__(self, problem):
        self.problem = problem
        self.x, self.y = [], []
        self.attempted_batches = 0
        self.attempted_points = 0

    def __getattr__(self, name):
        return getattr(self.problem, name)

    def evaluate(self, x):
        self.attempted_batches += 1
        self.attempted_points += len(x)
        y = self.problem.evaluate(x)
        self.x.append(x.detach().cpu().numpy().copy())
        self.y.append(y.detach().cpu().numpy().copy())
        return y


def make_solver(method, problem, prefs, config, *, seed=0):
    from libmoon.solver.gradient.methods import EPOSolver, MGDAUBSolver
    from libmoon.solver.gradient.methods.base_solver import GradAggSolver
    from libmoon.solver.gradient.methods.pmgda_solver import PMGDASolver
    from libmoon.solver.gradient.methods.moosvgd_solver import MOOSVGDSolver
    kwargs = dict(problem=problem, prefs=prefs, n_epoch=config['epochs'],
                  step_size=config['step_size'], tol=None)
    if method in ('ls', 'tche'):
        return GradAggSolver(**kwargs, agg_name='LS' if method == 'ls' else 'Tche')
    if method == 'mgda':
        return MGDAUBSolver(**kwargs)
    if method == 'epo':
        return EPOSolver(**kwargs)
    if method == 'pmgda':
        return PMGDASolver(**kwargs, sigma=.95, h_tol=.01)
    if method == 'spread':
        from libmoon.solver.gradient.methods import SPREADSolver
        return SPREADSolver(problem, n_epoch=config['epochs'], step_size=config['step_size'],
                            seed=seed, record_history=True)
    if method == 'most':
        from libmoon.solver.gradient.methods import MosTSolver
        return MosTSolver(**kwargs)
    if method == 'svgd':
        return MOOSVGDSolver(**kwargs, bandwidth=5e-6, kernel_mode='legacy')
    raise ValueError(method)


def run_one(config, spec, seed, method, folder, device):
    folder.mkdir(parents=True)
    base = get_problem(spec['name'], n_var=spec['n_var'])
    problem = RecordedProblem(base)
    initial, preferences = initial_state(config, spec, seed)
    front = reference_front(spec, config['front_samples'])
    initial_y = base.evaluate(initial)
    x = torch.as_tensor(initial.copy(), device=device, dtype=torch.float64)
    prefs = torch.as_tensor(preferences, device=device, dtype=torch.float64)
    torch.manual_seed(seed)
    np.random.seed(seed)
    record = dict(problem=spec['name'], method=method, seed=seed, status='failed',
                  initial=metrics(initial_y, front, spec['hv_ref']), final=None,
                  requested_updates=config['epochs'], completed_updates=None,
                  error=None, stop_reason=None)
    result = None
    if device == 'cuda':
        torch.cuda.synchronize()
    started = time.perf_counter()
    try:
        options = {'seed': seed} if method == 'spread' else {}
        solver = make_solver(method, problem, prefs, config, **options)
        result = solver.solve(x)
        if device == 'cuda':
            torch.cuda.synchronize()
        record['seconds_with_recording'] = time.perf_counter() - started
        if result['n_iter'] != config['epochs'] or result['stop_reason'] != 'max_epochs':
            raise AssertionError('Run did not consume the fixed update budget')
        # Directional PMGDA also evaluates one-row backtracking trials.  Those
        # calls are part of the cost, but not population-level HV observations.
        if method == 'spread':
            # Training, repulsion and Armijo trials can have the population size too.
            record['population_indices'] = result['population_indices']
            population_batches = [problem.y[i] for i in record['population_indices']]
        else:
            population_batches = [y for y in problem.y if len(y) == config['particles']]
        if len(population_batches) != config['epochs'] + 1 or len(problem.y[-1]) != config['particles']:
            raise AssertionError('Unexpected population objective evaluation count')
        np.testing.assert_array_equal(x.detach().cpu().numpy(), initial)
        np.testing.assert_allclose(result['y'], base.evaluate(result['x']), rtol=1e-10, atol=1e-12)
        if not np.isfinite(result['x']).all() or np.any(result['x'] < base.lbound) or np.any(result['x'] > base.ubound):
            raise AssertionError('Final decisions are nonfinite or outside problem bounds')
        record.update(status='completed', final=metrics(result['y'], front, spec['hv_ref']),
                      completed_updates=result['n_iter'], stop_reason=result['stop_reason'],
                      update_rule=result.get('update_rule', 'adam'))
    except Exception as error:
        record['error'] = dict(type=type(error).__name__, message=str(error))
        (folder / 'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
    record.setdefault('seconds_with_recording', time.perf_counter() - started)
    record['objective_batches'] = len(problem.y)
    record['point_evaluations'] = sum(len(batch) for batch in problem.y)
    record['attempted_objective_batches'] = problem.attempted_batches
    record['attempted_point_evaluations'] = problem.attempted_points
    sizes = [len(batch) for batch in problem.y]
    arrays = dict(initial_x=initial, initial_y=initial_y, preferences=preferences)
    if all(size == config['particles'] for size in sizes):
        # Preserve the original rectangular archive format when possible.
        arrays['trace_x'] = np.asarray(problem.x).reshape(-1, config['particles'], spec['n_var'])
        arrays['trace_y'] = np.asarray(problem.y).reshape(-1, config['particles'], 2)
    else:
        # Keep trial order and exact batch boundaries without an object array.
        arrays['trace_x'] = np.concatenate(problem.x, axis=0)
        arrays['trace_y'] = np.concatenate(problem.y, axis=0)
        arrays['trace_offsets'] = np.r_[0, np.cumsum(sizes, dtype=np.int64)]
    if record['status'] == 'completed':
        arrays.update(final_x=result['x'], final_y=result['y'], step_norms=result['step_norm_history'])
        arrays['hv_trace'] = np.asarray([hv_2d(y, spec['hv_ref']) for y in population_batches])
    np.savez_compressed(folder / 'arrays.npz', **arrays)
    record['arrays_sha256'] = _sha(folder / 'arrays.npz')
    (folder / 'record.json').write_text(_json(record), encoding='utf-8')
    return record


def summary_rows(config, records):
    rows = []
    for spec in config['problems']:
        for method in config['methods']:
            group = [r for r in records if r['problem'] == spec['name'] and r['method'] == method]
            good = [r for r in group if r['status'] == 'completed']
            row = dict(problem=spec['name'], method=method, planned=len(config['seeds']),
                       completed=len(good), failed=sum(r['status'] == 'failed' for r in group))
            # Do not rank an incomplete method by silently discarding failed seeds.
            for name in ('hv', 'igd_plus'):
                values = [r['final'][name] for r in good]
                all_complete = len(good) == len(config['seeds'])
                row[name + '_mean'] = float(np.mean(values)) if all_complete else None
                row[name + '_std'] = float(np.std(values, ddof=1)) if all_complete and len(values) > 1 else None
                row[name + '_initial_mean'] = float(np.mean([r['initial'][name] for r in group])) if group else None
            rows.append(row)
    return rows


def _write_summary(folder, rows):
    with (folder / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(config, output, device='cuda'):
    validate_config(config)
    if device not in ('cpu', 'cuda') or (device == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('Requested device is unavailable; select cpu explicitly if needed')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'protocol.json').write_text(_json(config), encoding='utf-8')
    package = Path(__file__).resolve().parent
    manifest = dict(status='running', protocol_sha256=_sha(output / 'protocol.json'), device=device,
                    started_at=datetime.now(timezone.utc).isoformat(), threads=torch.get_num_threads(),
                    gpu=torch.cuda.get_device_name(0) if device == 'cuda' else None,
                    python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                    packages={dist.metadata['Name']: dist.version for dist in metadata.distributions()},
                    solver_settings=dict(optimizer='Adam', optimizer_methods=['ls', 'tche', 'mgda', 'epo', 'svgd', 'most'],
                                         betas=[.9, .999], eps=1e-8, tol=None,
                                         projection_margin=1e-5,
                                         projection_margin_methods=['ls', 'tche', 'mgda', 'epo', 'svgd', 'most'],
                                         epo=dict(eps=1e-4, lp='GLPK'),
                                         pmgda=dict(sigma=.95, h_tol=.01, constraint='pbi', lp='GLPK',
                                                    update_rule='pmgda_directional_backtracking.v2', optimizer=None,
                                                    projection='problem_bounds'),
                                         most=dict(n_aux='auto', seed=0, tau=0.0),
                                         spread=dict(train_size=256, train_steps=256, width=32,
                                                     depth=2, inner_steps=4, sigma=.1, repulsion=1.,
                                                     rho=.1, seed='run', step_rule='armijo'),
                                         svgd=dict(kernel_mode='legacy', bandwidth=5e-6, gradient_normalization='none')),
                    source_sha256={p.relative_to(package).as_posix(): _sha(p) for p in sorted(package.rglob('*'))
                                   if p.is_file() and p.suffix in ('.py', '.json')}, records={}, fronts={})
    with zipfile.ZipFile(output / 'source_snapshot.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in manifest['source_sha256']:
            archive.write(package / relative, 'libmoon/' + relative)
    manifest['source_snapshot_sha256'] = _sha(output / 'source_snapshot.zip')
    (output / 'manifest.json').write_text(_json(manifest), encoding='utf-8')
    records = []
    for spec in config['problems']:
        front_file = output / (spec['name'] + '-front.npy')
        np.save(front_file, reference_front(spec, config['front_samples']))
        manifest['fronts'][front_file.name] = _sha(front_file)
        for seed in config['seeds']:
            for method in config['methods']:
                folder = output / spec['name'] / method / f'seed-{seed}'
                record = run_one(config, spec, seed, method, folder, device)
                records.append(record)
                relative = (folder / 'record.json').relative_to(output).as_posix()
                manifest['records'][relative] = _sha(folder / 'record.json')
                (output / 'manifest.json').write_text(_json(manifest), encoding='utf-8')
                print(f"{spec['name']} {method} seed={seed}: {record['status']}", flush=True)
    _write_summary(output, summary_rows(config, records))
    manifest['status'] = 'completed'  # Completed sweep may contain failed runs.
    manifest['finished_at'] = datetime.now(timezone.utc).isoformat()
    manifest['failed_runs'] = sum(record['status'] != 'completed' for record in records)
    manifest['summary_sha256'] = _sha(output / 'summary.csv')
    (output / 'manifest.json').write_text(_json(manifest), encoding='utf-8')
    return records


def _trace_batches(data, particles, n_var):
    """Read both historical rectangular and variable-size evaluation traces."""
    x, y = data['trace_x'], data['trace_y']
    if 'trace_offsets' not in data:
        assert x.ndim == y.ndim == 3 and x.shape[1:] == (particles, n_var)
        assert y.shape == (len(x), particles, 2)
        return list(zip(x, y))
    offsets = data['trace_offsets']
    assert x.ndim == y.ndim == 2 and x.shape[1:] == (n_var,) and y.shape == (len(x), 2)
    assert offsets.ndim == 1 and np.issubdtype(offsets.dtype, np.integer)
    assert len(offsets) and offsets[0] == 0 and offsets[-1] == len(x)
    assert np.all(np.diff(offsets) > 0)
    return [(x[a:b], y[a:b]) for a, b in zip(offsets[:-1], offsets[1:])]


def verify_benchmark(output):
    """Replay all stored objectives/metrics; never optimize or rerun a failed seed."""
    output = Path(output)
    config = json.loads((output / 'protocol.json').read_text())
    validate_config(config)
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['status'] == 'completed', 'Interrupted sweep'
    assert _sha(output / 'protocol.json') == manifest['protocol_sha256'], 'Protocol hash mismatch'
    assert _sha(output / 'summary.csv') == manifest['summary_sha256'], 'Summary hash mismatch'
    assert _sha(output / 'source_snapshot.zip') == manifest['source_snapshot_sha256'], 'Source snapshot hash mismatch'
    with zipfile.ZipFile(output / 'source_snapshot.zip') as archive:
        for relative, digest in manifest['source_sha256'].items():
            assert hashlib.sha256(archive.read('libmoon/' + relative)).hexdigest() == digest
    expected = {f"{spec['name']}/{method}/seed-{seed}/record.json"
                for spec in config['problems'] for method in config['methods'] for seed in config['seeds']}
    assert set(manifest['records']) == expected, 'Missing/extra runs'
    records = []
    for spec in config['problems']:
        problem = get_problem(spec['name'], n_var=spec['n_var'])
        front_path = output / (spec['name'] + '-front.npy')
        assert _sha(front_path) == manifest['fronts'][front_path.name], 'Front hash mismatch'
        front = np.load(front_path)
        np.testing.assert_array_equal(front, reference_front(spec, config['front_samples']))
        for method in config['methods']:
            for seed in config['seeds']:
                relative = f"{spec['name']}/{method}/seed-{seed}/record.json"
                path = output / relative
                assert _sha(path) == manifest['records'][relative], 'Record hash mismatch'
                record = json.loads(path.read_text())
                assert (record['problem'], record['method'], record['seed']) == (spec['name'], method, seed)
                assert record['status'] in ('completed', 'failed')
                assert _sha(path.parent / 'arrays.npz') == record['arrays_sha256'], 'Array hash mismatch'
                with np.load(path.parent / 'arrays.npz') as data:
                    initial, prefs = initial_state(config, spec, seed)
                    np.testing.assert_array_equal(data['initial_x'], initial)
                    np.testing.assert_array_equal(data['preferences'], prefs)
                    np.testing.assert_allclose(data['initial_y'], problem.evaluate(initial), rtol=1e-10, atol=1e-12)
                    assert record['initial'] == metrics(data['initial_y'], front, spec['hv_ref'])
                    batches = _trace_batches(data, config['particles'], spec['n_var'])
                    assert len(batches) == record['objective_batches']
                    assert record['point_evaluations'] == sum(len(y) for _, y in batches)
                    assert record.get('attempted_objective_batches', len(batches)) >= len(batches)
                    assert record.get('attempted_point_evaluations', record['point_evaluations']) >= record['point_evaluations']
                    for x, y in batches:
                        np.testing.assert_allclose(y, problem.evaluate(x), rtol=1e-10, atol=1e-12, equal_nan=True)
                    if record['status'] == 'completed':
                        assert record['completed_updates'] == config['epochs']
                        if method == 'spread':
                            indices = record['population_indices']
                            assert indices[0] == 0 and indices[-1] == len(batches) - 1
                            assert np.all(np.diff(indices) > 0)
                            population_batches = [batches[i] for i in indices]
                            assert all(len(y) == config['particles'] for _, y in population_batches)
                        else:
                            population_batches = [(x, y) for x, y in batches if len(y) == config['particles']]
                        assert len(population_batches) == config['epochs'] + 1
                        assert batches and len(batches[-1][1]) == config['particles']
                        assert np.isfinite(data['trace_x']).all() and np.isfinite(data['trace_y']).all()
                        assert np.all(data['trace_x'] >= problem.lbound) and np.all(data['trace_x'] <= problem.ubound)
                        np.testing.assert_array_equal(data['final_x'], batches[-1][0])
                        np.testing.assert_array_equal(data['final_y'], batches[-1][1])
                        np.testing.assert_allclose(data['hv_trace'], [hv_2d(y, spec['hv_ref']) for _, y in population_batches], rtol=1e-10, atol=1e-12)
                        recomputed = metrics(data['final_y'], front, spec['hv_ref'])
                        assert record['final'] == recomputed
                    else:
                        assert record['final'] is None and record['error'] is not None
                records.append(record)
    assert manifest['failed_runs'] == sum(record['status'] == 'failed' for record in records)
    with (output / 'summary.csv').open(newline='', encoding='utf-8') as stream:
        actual = list(csv.DictReader(stream))
    expected_rows = [{key: '' if value is None else str(value) for key, value in row.items()}
                     for row in summary_rows(config, records)]
    assert actual == expected_rows, 'Summary does not reproduce stored run records'
    return dict(runs=len(records), failed_runs=manifest['failed_runs'], replay='passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--verify', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.verify:
        print(_json(verify_benchmark(args.verify)))
        return
    if args.output is None:
        parser.error('--output is required for a run')
    config = default_config() if args.config is None else json.loads(args.config.read_text())
    records = run_benchmark(config, args.output, args.device)
    print(_json(verify_benchmark(args.output)))
    if any(record['status'] == 'failed' for record in records):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
