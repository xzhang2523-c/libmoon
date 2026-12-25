"""Unified tabular trial evidence audit; no gradient/Adam trajectory claim."""
import hashlib
import json
from pathlib import Path

from scripts.audit_tabular_checkpoint import audit_checkpoint_predictions
from scripts.audit_tabular_training import audit_training_records
from scripts.audit_tabular_validation import _equal, audit_validation
from scripts.benchmark_vlmop1 import config_digest
from scripts.tabular_checkpoint import dataset_identity, restore_checkpoint
from scripts.tabular_training import initialized_network, parameter_digest
from scripts.audit_tabular_trajectory import audit_epoch_trajectory


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def audit_trial(folder, *, train, validation, expected_identity, expected_config, device='cpu', replay_completed_training=False):
    """Expected identity/config must originate outside the inspected trial.

Failed runs retain a partial-evidence status. A failure during validation may
leave unrecorded forward work; completed saved validation rows are reported as
such, never silently equated with attempted computation.
"""
    folder = Path(folder).resolve()
    result = read(folder/'result.json')
    files = {p.relative_to(folder).as_posix(): p for p in folder.rglob('*') if p.is_file() and p != folder/'result.json'}
    inventory = result['artifacts']
    if set(files) != set(inventory):
        raise ValueError('Artifact inventory mismatch')
    for name, path in files.items():
        if not path.resolve().is_relative_to(folder) or hashlib.sha256(path.read_bytes()).hexdigest() != inventory[name]:
            raise ValueError(f'Artifact checksum/path mismatch: {name}')
    training = audit_training_records(folder, train=train, expected_identity=expected_identity, expected_config=expected_config)
    if train.split != 'train' or validation.split != 'val':
        raise ValueError('Train/validation splits required')
    data = {'train': dataset_identity(train), 'val': dataset_identity(validation)}
    _equal(read(folder/'started.json')['data_identity'], data, 'data_identity')
    if result['run_id'] != config_digest(expected_identity)[:24]:
        raise ValueError('Run ID mismatch')
    prefs = [[p, 1-p] for p in expected_config['preference_first_coordinates']]
    expected = dict(seed=expected_identity['seed'], epoch_completed=0,
                    batch_size=expected_config['batch_size'], scheme=expected_identity['scheme'],
                    preferences=prefs, learning_rate=expected_identity['learning_rate'])
    models, optimizers, _ = restore_checkpoint(folder/'initial', expected_protocol_digest=expected_identity['protocol_digest'],
                                              expected_data_identity=data, expected_training=expected, device='cpu')
    reference = initialized_network(train.x.shape[1], expected_identity['seed'])
    if any(parameter_digest(m) != parameter_digest(reference) for m in models) or any(o.state for o in optimizers):
        raise ValueError('Initial weights or optimizer state mismatch')
    if result['trainable_parameters'] != sum(p.numel() for m in models for p in m.parameters()):
        raise ValueError('Parameter count mismatch')
    completed = result['completed_epochs']; budget = expected_config['max_development_epochs']
    if len(result['validation_records']) != budget:
        raise ValueError('Validation record coverage mismatch')
    epoch_audits = []; trajectory_audits = []; saved_forward_rows = 0; checkpoint_forward_rows = 0
    for epoch in range(1, budget+1):
        record = result['validation_records'][epoch-1]
        current = folder/f'epoch-{epoch:03d}'
        if epoch <= completed:
            expected['epoch_completed'] = epoch
            report = audit_checkpoint_predictions(current, train=train, validation=validation,
                                                  expected_protocol_digest=expected_identity['protocol_digest'],
                                                  expected_training=expected, device=device)
            metric = report['validation_metrics']
            wanted = dict(expected_identity, epoch=epoch, split='val',
                          status='completed' if metric['selection_hv'] is not None else 'invalid_validation',
                          selection_hv=metric['selection_hv'], mean_bce=metric['mean_bce'])
            _equal(read(current/'record.json'), wanted, 'epoch_record')
            epoch_audits.append(report)
            if replay_completed_training:
                trajectory_audits.append(audit_epoch_trajectory(
                    folder, train=train, validation=validation, expected_protocol_digest=expected_identity['protocol_digest'],
                    expected_training=expected, device=device))
            saved_forward_rows += report['prediction_count']; checkpoint_forward_rows += report['prediction_count']
        else:
            wanted = dict(expected_identity, epoch=epoch, split='val',
                          status=result['status'] if epoch == completed+1 else 'not_run_after_failure',
                          selection_hv=None, mean_bce=None)
            if (current/'record.json').exists():
                raise ValueError('Failed/unrun epoch has a committed validation record')
            # An error while saving a checkpoint can leave a valid metrics pair.
            # Audit that pair without claiming a committed checkpoint exists.
            present = [(current/name).exists() for name in ['validation.npz', 'validation-metrics.json']]
            if all(present):
                audit_validation(current, expected_dataset=validation, expected_preferences=prefs)
                saved_forward_rows += len(validation.x)*len(prefs)
            elif any(present):
                raise ValueError('Incomplete validation artifact pair requires recovery audit')
        _equal(record, wanted, 'result_validation_record')
    if type(result['validation_forward_examples']) is not int or result['validation_forward_examples'] != saved_forward_rows:
        raise ValueError('Recorded validation forward count lacks matching artifacts')
    failed = result['status'] != 'completed'
    if failed and (not (folder/'error.log').is_file() or not (folder/'error.log').stat().st_size):
        raise ValueError('Failure traceback missing')
    return dict(status='partial_evidence_validated' if failed else 'completed_evidence_validated',
                trial_status=result['status'], artifact_count=len(files), completed_epochs=completed,
                training=training, checkpoint_prediction_rows=checkpoint_forward_rows,
                saved_validation_prediction_rows=saved_forward_rows, epoch_audits=epoch_audits,
                completed_epoch_trajectory_audits=trajectory_audits,
                objective_and_optimizer_trajectory_verified=bool(replay_completed_training and not failed),
                attempted_validation_work_verified=False,
                scope='artifact_integrity_identity_schedules_counters_checkpoint_predictions_metrics')
