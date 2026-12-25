"""Prepare an epoch-boundary continuation without modifying interrupted evidence.

Experimental additive adapter: callers must hold the experiment execution lock
and verify frozen source/runtime identity before using it for formal experiments.
Only externally interrupted, nonterminal trials are eligible. No score selection.
"""
import hashlib
import json
from pathlib import Path
import shutil

from scripts.audit_tabular_training import audit_trace
from scripts.audit_tabular_validation import audit_validation, _equal
from scripts.benchmark_vlmop1 import write_json
from scripts.tabular_checkpoint import restore_checkpoint


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def inventory(folder):
    folder = Path(folder).resolve()
    files = {}
    for path in folder.rglob('*'):
        if path.is_symlink() or not path.resolve().is_relative_to(folder):
            raise ValueError('Linked/outside evidence paths are not supported')
        if path.is_file():
            files[path.relative_to(folder).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def checkpoint_integrity(folder, expected, data, protocol_digest):
    """Validate complete bank checksums without allocating every saved network."""
    marker = read(folder/'COMPLETE.json')
    raw = (folder/'metadata.json').read_bytes()
    if marker != dict(status='complete', metadata_sha256=hashlib.sha256(raw).hexdigest()):
        raise ValueError('Checkpoint commit/checksum mismatch')
    meta = json.loads(raw)
    if meta['protocol_digest'] != protocol_digest or meta['data_identity'] != data:
        raise ValueError('Checkpoint data/protocol mismatch')
    if any(meta[k] != v for k, v in expected.items() if k != 'learning_rate'):
        raise ValueError('Checkpoint training identity mismatch')
    count = 1 if expected['scheme'] == 'preference_conditioned' else len(expected['preferences'])
    names = [f'model-{i:02d}.pt' for i in range(count)]
    if [item['file'] for item in meta['models']] != names:
        raise ValueError('Incomplete or unordered checkpoint model bank')
    if {p.name for p in folder.iterdir()} != set(names)|{'metadata.json', 'COMPLETE.json'}:
        raise ValueError('Checkpoint inventory mismatch')
    for item in meta['models']:
        if item['learning_rate'] != expected['learning_rate']:
            raise ValueError('Checkpoint learning rate mismatch')
        if hashlib.sha256((folder/item['file']).read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Checkpoint state checksum mismatch')


def prepare_resume(source, destination, *, train, validation, identity, config, data, reason):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if not reason.strip():
        raise ValueError('Explicit interruption/recovery reason required')
    if not source.is_dir() or destination.exists() or source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError('Existing source and separate new destination required')
    if any((source/name).exists() for name in ('result.json', 'failure.json', 'error.log')):
        raise ValueError('Terminal or recorded algorithm failures cannot be resumed')
    started = read(source/'started.json')
    if started != dict(identity, data_identity=data, config=config):
        raise ValueError('Resume identity/config/data mismatch')
    # Bind the source before reading/copying; it must be quiescent under the lock.
    source_hashes = inventory(source)
    prefs = [[p, 1-p] for p in config['preference_first_coordinates']]
    expected = dict(seed=identity['seed'], epoch_completed=0,
                    batch_size=config['batch_size'], scheme=identity['scheme'],
                    preferences=prefs, learning_rate=identity['learning_rate'])
    count = 1 if identity['scheme'] == 'preference_conditioned' else len(prefs)
    checkpoint_integrity(source/'initial', expected, data, identity['protocol_digest'])
    records = []; updates = 0; examples = 0
    budget = config['max_development_epochs']
    epoch_dirs = sorted(p.name for p in source.glob('epoch-*'))
    if epoch_dirs != [f'epoch-{e:03d}' for e in range(1, len(epoch_dirs)+1)] or len(epoch_dirs) > budget:
        raise ValueError('Missing, noncontiguous or unexpected epoch directory')
    for epoch in range(1, len(epoch_dirs)+1):
        current = source/f'epoch-{epoch:03d}'
        if not (current/'record.json').exists():
            if epoch != len(epoch_dirs):
                raise ValueError('Uncommitted epoch inside completed prefix')
            break  # only the final uncommitted epoch is discarded from continuation
        expected['epoch_completed'] = epoch
        checkpoint_integrity(current/'checkpoint', expected, data, identity['protocol_digest'])
        required = {'checkpoint', 'record.json', 'validation.npz', 'validation-metrics.json'}
        required |= {f'train-{i:02d}.npz' for i in range(count)}
        if {p.name for p in current.iterdir()} != required:
            raise ValueError('Committed epoch inventory mismatch')
        for index in range(count):
            audit = audit_trace(current/f'train-{index:02d}.npz', row_indices=train.row_indices,
                                seed=identity['seed'], epoch=epoch-1, batch_size=config['batch_size'],
                                fixed_preference=prefs[index] if identity['scheme'] == 'independent_fixed_preference_bank' else None)
            updates += audit['completed_optimizer_updates']
            examples += audit['completed_training_examples']
        audit_validation(current, expected_dataset=validation, expected_preferences=prefs)
        metrics = read(current/'validation-metrics.json')
        record = dict(identity, epoch=epoch, split='val',
                      status='completed' if metrics['selection_status'] == 'valid' else 'invalid_validation',
                      selection_hv=metrics['selection_hv'], mean_bce=metrics['mean_bce'])
        _equal(read(current/'record.json'), record, 'resume_record')
        records.append(record)
    completed = len(records)
    expected['epoch_completed'] = completed
    checkpoint = source/f'epoch-{completed:03d}'/'checkpoint' if completed else source/'initial'
    models, optimizers, _ = restore_checkpoint(checkpoint,
        expected_protocol_digest=identity['protocol_digest'], expected_data_identity=data,
        expected_training=expected, device=config['device'])
    # Copy into a new attempt. The original, including unfinished model traces,
    # remains intact; no hardlinks and no in-place rollback of evidence.
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source/'started.json', destination/'started.json')
    shutil.copytree(source/'initial', destination/'initial')
    for epoch in range(1, completed+1):
        shutil.copytree(source/f'epoch-{epoch:03d}', destination/f'epoch-{epoch:03d}')
    for name, digest in inventory(destination).items():
        if digest != source_hashes.get(name):
            raise ValueError('Source changed during resume preparation')
    write_json(destination/'resume.json', dict(schema_version=1, reason=reason,
        source=str(source), source_sha256=source_hashes, resumed_after_epoch=completed,
        next_epoch=completed+1, protocol_digest=identity['protocol_digest'],
        prior_elapsed_seconds=None, discarded_partial_compute='unknown',
        timing_scope='new segment measured separately; full attempt time unavailable',
        acceptance='requires normal full trajectory audit after completion'))
    return models, optimizers, records, updates, examples, completed*len(validation.x)*len(prefs)
