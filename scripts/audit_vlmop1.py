"""Independently audit VLMOP1 decisions, metrics, histories and provenance.

Uses NumPy formulas and rectangle areas, not the benchmark's problem class,
pymoo indicators or KDTree implementation. This checks saved evidence; it
does not establish equivalence to the algorithms' original papers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def independent_metrics(y, reference_points, hv_reference):
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != 2 or not len(y) or not np.isfinite(y).all():
        raise ValueError('Invalid objectives')
    unique = np.unique(y, axis=0)
    dominated = np.array([np.any(np.all(unique <= point, axis=1)
                                & np.any(unique < point, axis=1)) for point in unique])
    front = unique[~dominated]
    t = np.linspace(0, 1, reference_points)
    reference = np.column_stack(((1 - t) ** 2, t ** 2))
    igd = np.sqrt(((reference[:, None] - front[None]) ** 2).sum(axis=2)).min(axis=1).mean()
    gd = np.sqrt(((y[:, None] - reference[None]) ** 2).sum(axis=2)).min(axis=1).mean()
    ref = np.asarray(hv_reference)
    eligible = front[np.all(front < ref, axis=1)]
    height, hv = ref[1], 0.0
    for point in eligible[np.argsort(eligible[:, 0])]:
        hv += (ref[0] - point[0]) * (height - point[1])
        height = point[1]
    return dict(hv=float(hv), igd=float(igd), gd=float(gd), nondominated_unique=len(front))


def require_close(actual, expected, label, rtol=1e-8, atol=1e-10):
    if not np.allclose(actual, expected, rtol=rtol, atol=atol):
        raise ValueError(f'{label} mismatch')


def audit_run(path, config, fingerprint):
    record = json.loads(path.read_text(encoding='utf-8'))
    method, seed = path.parent.parent.name, int(path.parent.name.removeprefix('seed-'))
    if (record.get('method'), record.get('seed'), record.get('config_sha256')) != (method, seed, fingerprint):
        raise ValueError(f'Metadata mismatch: {path}')
    if record['status'] == 'failed':
        if not record.get('error'):
            raise ValueError(f'Failed outcome lacks error: {path}')
        return dict(method=method, seed=seed, status='failed', error=record['error'])
    if record['status'] != 'ok' or record.get('completed_steps') != config['steps']:
        raise ValueError(f'Unfinished outcome: {path}')
    with np.load(path.with_name('solutions.npz'), allow_pickle=False) as raw:
        x, y = raw['x'], raw['y']
        if x.shape != (config['solutions'], config['n_var']) or y.shape != (config['solutions'], 2):
            raise ValueError(f'Cardinality mismatch: {path}')
        if not np.isfinite(x).all() or np.any(np.abs(x) > 1.00001):
            raise ValueError(f'Infeasible decisions: {path}')
        x64 = x.astype(np.float64)
        shift = 1 / np.sqrt(config['n_var'])
        expected_y = np.column_stack((((x64 - shift) ** 2).sum(axis=1),
                                      ((x64 + shift) ** 2).sum(axis=1))) / 4
        require_close(y, expected_y, 'Objectives from decisions', rtol=1e-5, atol=1e-6)
        calculated = independent_metrics(y, config['reference_points'], config['hv_reference'])
        for key, value in calculated.items():
            require_close(record['metrics'][key], value, key)
        projected = np.clip(x64.mean(axis=1), -shift, shift)
        ps_distance = np.sqrt(((x64 - projected[:, None]) ** 2).sum(axis=1)).mean()
        require_close(record['metrics']['ps_distance'], ps_distance, 'Pareto-set distance')
        steps = [0] + sorted(set(range(config['checkpoint_interval'], config['steps'] + 1,
                                      config['checkpoint_interval'])) | {config['steps']})
        if [point['step'] for point in record['history']] != steps:
            raise ValueError(f'Checkpoint schedule mismatch: {path}')
        # Both paths evaluate float32 training objectives; PSL final NumPy
        # evaluation can differ by small rounding from its Torch callback.
        for key in ('hv', 'igd', 'gd'):
            require_close(record['history'][-1][key], calculated[key], f'Final checkpoint {key}',
                          rtol=1e-4, atol=1e-6)
        if method.startswith('grad_'):
            expected_x0 = np.random.default_rng(seed).uniform(-1, 1, x.shape).astype(np.float32)
            require_close(raw['x_initial'], expected_x0, 'Initial decisions', rtol=0, atol=0)
            initial = expected_x0.astype(np.float64)
            initial_y = np.column_stack((((initial - shift) ** 2).sum(axis=1),
                                          ((initial + shift) ** 2).sum(axis=1))) / 4
            for key, value in independent_metrics(initial_y, config['reference_points'], config['hv_reference']).items():
                require_close(record['history'][0][key], value, f'Initial checkpoint {key}',
                              rtol=1e-5, atol=1e-6)
            history = raw['objective_history']
            if history.shape != (config['steps'], config['solutions'], 2) or not np.isfinite(history).all():
                raise ValueError(f'Invalid objective history: {path}')
            require_close(history[-1], y, 'Final saved objectives', rtol=1e-5, atol=1e-6)
            for point in record['history'][1:]:
                expected = independent_metrics(history[point['step'] - 1], config['reference_points'],
                                               config['hv_reference'])
                for key, value in expected.items():
                    require_close(point[key], value, f'Checkpoint {point["step"]} {key}')
        else:
            losses = raw['training_loss']
            if losses.shape != (config['steps'],) or not np.isfinite(losses).all():
                raise ValueError(f'Invalid training loss history: {path}')
        if not np.isfinite(record['train_seconds']) or record['train_seconds'] < 0:
            raise ValueError(f'Invalid timing: {path}')
    return dict(method=method, seed=seed, status='ok')


def check_source_archive(archive, expected_hashes):
    """Check frozen source bytes without extracting or executing the archive."""
    with zipfile.ZipFile(archive) as source:
        for name, expected in expected_hashes.items():
            try:
                content = source.read(name)
            except KeyError as exc:
                raise ValueError(f'Archived source missing: {name}') from exc
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f'Archived source hash mismatch: {name}')
    return dict(archive=archive.name, sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                checked_files=len(expected_hashes), all_source_hashes_match=True)


def audit(folder, allow_incomplete=False, require_current_source=False, source_archive=None):
    config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    source_mismatches = []
    for name, expected in config['source_sha256'].items():
        source = ROOT / name
        if not source.exists() or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            source_mismatches.append(name)
    if require_current_source and source_mismatches:
        raise ValueError(f'Source hashes differ: {source_mismatches}')
    archived_source = (check_source_archive(source_archive, config['source_sha256'])
                       if source_archive is not None else None)
    outcomes, missing = [], []
    for method in config['methods']:
        for seed in config['seeds']:
            path = folder / 'runs' / method / f'seed-{seed}' / 'result.json'
            if not path.exists():
                missing.append(dict(method=method, seed=seed))
            else:
                outcomes.append(audit_run(path, config, fingerprint))
    if missing and not allow_incomplete:
        raise ValueError(f'{len(missing)} missing outcomes')
    manifest = {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(folder.rglob('*'))
                if p.is_file() and p.name in ('result.json', 'solutions.npz', 'config.json',
                                            'environment.json', 'environment.txt')}
    return dict(evidence_checks_passed=True, config_sha256=fingerprint, outcomes=len(outcomes),
                successful=sum(o['status'] == 'ok' for o in outcomes),
                failed=sum(o['status'] == 'failed' for o in outcomes), missing=missing,
                current_source_matches=not source_mismatches, source_mismatches=source_mismatches,
                archived_source=archived_source,
                checks=['decision/objective consistency', 'finite box-feasible decisions',
                        'independent 2D HV, IGD, GD and nondominated count', 'Pareto-set distance',
                        'fixed cardinality, steps and checkpoint schedule',
                        'gradient initialization and checkpoint metrics', 'PSL finite loss history'],
                limitations=['PSL intermediate model weights are not saved; intermediate PSL metrics cannot be independently recomputed.',
                             'A recorded numerical failure is a complete outcome, not successful optimization.',
                             'The audit does not verify the original papers or reproducibility across hardware.'],
                files_sha256=manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-incomplete', action='store_true')
    parser.add_argument('--require-current-source', action='store_true')
    parser.add_argument('--source-archive', type=Path,
                        help='Verify original source SHA-256 hashes from a frozen ZIP; current source differences remain visible')
    args = parser.parse_args()
    result = audit(args.input.resolve(), args.allow_incomplete, args.require_current_source, args.source_archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in ('files_sha256', 'source_mismatches')}, indent=2))


if __name__ == '__main__':
    main()
