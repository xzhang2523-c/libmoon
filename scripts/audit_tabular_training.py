"""Audit recorded training schedules/scalarization and completed-update counts.

Does not replay gradients/Adam or verify that recorded objective values came
from the checkpoint trajectory. It verifies the declared recording contract.
"""
import json
from pathlib import Path

import numpy as np


def audit_trace(path, *, row_indices, seed, epoch, batch_size, fixed_preference=None, partial=False):
    """Epoch is zero-based. A partial trace must be a nonempty batch prefix."""
    rows = np.asarray(row_indices)
    if rows.ndim != 1 or not len(rows) or rows.dtype.kind not in 'iu' or len(np.unique(rows)) != len(rows):
        raise ValueError('Unique integer training row IDs required')
    if any(type(v) is not int for v in (seed, epoch, batch_size)) or min(seed, epoch) < 0 or batch_size < 1:
        raise ValueError('Invalid training schedule identity')
    order = np.random.default_rng(np.random.SeedSequence([seed, 0, epoch])).permutation(len(rows))
    sizes = np.asarray([min(batch_size, len(rows)-i) for i in range(0, len(rows), batch_size)])
    if fixed_preference is None:
        prefs = np.random.default_rng(np.random.SeedSequence([seed, 1, epoch])).dirichlet([1., 1.], size=len(sizes))
    else:
        fixed = np.asarray(fixed_preference, dtype=float)
        if fixed.shape != (2,) or not np.isfinite(fixed).all() or np.any(fixed <= 0) or not np.isclose(fixed.sum(), 1):
            raise ValueError('Positive fixed simplex preference required')
        prefs = np.tile(fixed, (len(sizes), 1))
    prefs = prefs.astype(np.float32)
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != {'row_indices', 'batch_rows', 'preferences', 'objectives', 'scalar_losses'}:
            raise ValueError('Unexpected training trace fields')
        arrays = {key: saved[key] for key in saved.files}
    batches = arrays['batch_rows']; count = len(batches)
    if batches.ndim != 1 or batches.dtype.kind not in 'iu' or not 1 <= count <= len(sizes) or (not partial and count != len(sizes)):
        raise ValueError('Invalid completed batch count')
    if not np.array_equal(batches, sizes[:count]):
        raise ValueError('Batch size sequence mismatch')
    seen = arrays['row_indices']; expected_rows = rows[order[:int(batches.sum())]]
    if seen.dtype != rows.dtype or not np.array_equal(seen, expected_rows):
        raise ValueError('Training row sequence mismatch')
    if arrays['preferences'].dtype != np.float32 or not np.array_equal(arrays['preferences'], prefs[:count]):
        raise ValueError('Training preference sequence mismatch')
    values = arrays['objectives']; scalars = arrays['scalar_losses']
    if values.shape != (count, 2) or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError('Invalid objective trace')
    if scalars.shape != (count,) or scalars.dtype != np.float64 or not np.isfinite(scalars).all():
        raise ValueError('Invalid scalar loss trace')
    # Float32 GPU division may differ from NumPy division by a rounding unit.
    # Compare with a fixed two-ULP allowance, never a data-fitted tolerance.
    expected_scalar = np.max(values/prefs[:count], axis=1)
    if not np.isfinite(expected_scalar).all():
        raise ValueError('Nonfinite reconstructed scalarization')
    tolerance = 2*np.abs(np.spacing(expected_scalar).astype(np.float64))
    error = np.abs(scalars-expected_scalar.astype(np.float64))
    if np.any(error > tolerance):
        raise ValueError('Scalarization mismatch')
    return dict(completed_optimizer_updates=count, completed_training_examples=len(seen),
                max_scalarization_error=float(error.max()), partial=partial)


def audit_training_records(folder, *, train, expected_identity, expected_config):
    """Reconcile saved full batches and failure prefix with terminal counters.

The caller supplies the expected trial identity/config, not values copied from
the result under inspection. Artifact integrity/checkpoint audits are separate.
"""
    folder = Path(folder)
    if train.split != 'train':
        raise ValueError('Training split required')
    result = json.loads((folder/'result.json').read_text(encoding='utf-8'))
    started = json.loads((folder/'started.json').read_text(encoding='utf-8'))
    keys = {'dataset', 'scheme', 'seed', 'learning_rate', 'phase', 'protocol_digest'}
    if set(expected_identity) != keys or any(result.get(k) != v or started.get(k) != v for k, v in expected_identity.items()):
        raise ValueError('Trial identity mismatch')
    if started['config'] != expected_config:
        raise ValueError('Trial configuration mismatch')
    from scripts.tabular_checkpoint import dataset_identity
    if started['data_identity']['train'] != dataset_identity(train):
        raise ValueError('Training data identity mismatch')
    scheme = expected_identity['scheme']
    if scheme not in {'preference_conditioned', 'independent_fixed_preference_bank'}:
        raise ValueError('Unknown training scheme')
    prefs = [[p, 1-p] for p in expected_config['preference_first_coordinates']]
    models = 1 if scheme == 'preference_conditioned' else len(prefs)
    budget = expected_config['max_development_epochs']; completed = result['completed_epochs']
    if type(completed) is not int or not 0 <= completed <= budget or result['model_count'] != models:
        raise ValueError('Epoch/model count mismatch')
    status = result['status']
    if status == 'completed':
        if completed != budget or (folder/'failure.json').exists() or (folder/'partial-training.npz').exists():
            raise ValueError('Completed trial has incomplete or failed evidence')
        last = budget; active_model = None
    elif status in {'algorithm_error', 'nonfinite'}:
        failure = json.loads((folder/'failure.json').read_text(encoding='utf-8'))
        last = failure['epoch']; active_model = failure['model_index']
        if type(last) is not int or last != completed+1 or last > budget or type(active_model) is not int or not 0 <= active_model < models:
            raise ValueError('Invalid failure position')
    else:
        raise ValueError('Unknown terminal status')
    if {p.name for p in folder.glob('epoch-*')} != {f'epoch-{e:03d}' for e in range(1, last+1)}:
        raise ValueError('Missing or unexpected epoch directory')
    audits = []; seen_files = set()
    for epoch in range(1, last+1):
        current = folder/f'epoch-{epoch:03d}'
        names = {p.name for p in current.glob('train-*')}
        ordered = [f'train-{i:02d}.npz' for i in range(models)]
        count = len(names)
        if names != set(ordered[:count]) or (epoch <= completed and count != models):
            raise ValueError('Incomplete or unordered model training traces')
        if epoch > completed and count not in {active_model, active_model+1}:
            raise ValueError('Failure model does not follow completed traces')
        for i in range(count):
            path = current/ordered[i]; seen_files.add(path)
            audits.append(audit_trace(path, row_indices=train.row_indices, seed=expected_identity['seed'],
                                       epoch=epoch-1, batch_size=expected_config['batch_size'],
                                       fixed_preference=prefs[i] if scheme == 'independent_fixed_preference_bank' else None))
    prefix = folder/'partial-training.npz'
    if prefix.exists():
        if (folder/f'epoch-{last:03d}'/f'train-{active_model:02d}.npz').exists():
            raise ValueError('Partial prefix duplicates an already recorded model')
        audits.append(audit_trace(prefix, row_indices=train.row_indices, seed=expected_identity['seed'],
                                   epoch=last-1, batch_size=expected_config['batch_size'], partial=True,
                                   fixed_preference=prefs[active_model] if scheme == 'independent_fixed_preference_bank' else None))
    if set(folder.rglob('train-*.npz')) != seen_files:
        raise ValueError('Unaccounted training traces')
    totals = {key: sum(a[key] for a in audits) for key in ['completed_optimizer_updates', 'completed_training_examples']}
    for key, value in totals.items():
        if type(result[key]) is not int or result[key] != value:
            raise ValueError(f'{key} mismatch')
    return dict(status='validated', **totals, trace_count=len(audits),
                scope='recorded_schedules_scalarization_and_completed_update_counts',
                objective_values_and_optimizer_trajectory_verified=False)
