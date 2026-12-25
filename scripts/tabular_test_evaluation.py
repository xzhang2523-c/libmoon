"""Score a fixed final checkpoint on test, with independently auditable predictions.

This is an evaluation primitive, not a final-grid executor or a selection API.
The caller must bind the selected checkpoint and data to its frozen final plan.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch
from pymoo.indicators.hv import HV

from libmoon.metrics.fairness import binary_fairness_report
from libmoon.metrics.prediction import compare_logits
from scripts.benchmark_vlmop1 import write_json
from scripts.tabular_checkpoint import dataset_identity, restore_checkpoint


def test_inputs(dataset, preferences):
    if dataset.split != 'test':
        raise ValueError('Final scoring requires test split')
    labels = dataset.y.detach().cpu().numpy(); groups = dataset.s.detach().cpu().numpy()
    rows = np.asarray(dataset.row_indices); prefs = np.asarray(preferences, dtype=np.float32)
    if not len(labels) or labels.shape != groups.shape or labels.ndim != 1 or rows.shape != labels.shape:
        raise ValueError('Nonempty aligned test identities required')
    if not np.isin(labels, [0, 1]).all() or not np.isin(groups, [0, 1]).all() or len(np.unique(rows)) != len(rows):
        raise ValueError('Binary labels/groups and unique test rows required')
    if prefs.ndim != 2 or prefs.shape[1] != 2 or not len(prefs) or not np.isfinite(prefs).all() or np.any(prefs <= 0) or not np.allclose(prefs.sum(1), 1):
        raise ValueError('Positive simplex preferences required')
    return dict(labels=labels, sensitive=groups, row_indices=rows, preferences=prefs)


def predict(models, dataset, preferences, batch_size):
    if type(batch_size) is not int or batch_size < 1 or len(models) not in {1, len(preferences)}:
        raise ValueError('Positive batch size and full model bank required')
    outputs = []
    for index, pref in enumerate(preferences):
        model = models[0] if len(models) == 1 else models[index]
        previous = model.training; model.eval(); device = next(model.parameters()).device
        try:
            with torch.no_grad():
                logits = torch.cat([model(dataset.x[start:start+batch_size].to(device),
                                          torch.tensor(pref, device=device))['logits']
                                    for start in range(0, len(dataset.x), batch_size)]).cpu().numpy()
        finally:
            model.train(previous)
        if logits.dtype != np.float32 or logits.shape != (len(dataset.x),) or not np.isfinite(logits).all():
            raise ValueError('Finite complete float32 predictions required')
        outputs.append(logits)
    return np.stack(outputs)


def metrics(logits, labels, groups):
    reports = []
    for z in logits:
        report = binary_fairness_report(z, labels, groups, threshold=.5)
        values = z.astype(np.float64)
        report['bce'] = float(np.mean(np.logaddexp(0, values)-labels*values))
        pos = int((labels == 1).sum()); neg = len(labels)-pos
        report['balanced_accuracy'] = .5*(sum(g['tp'] for g in report['groups'].values())/pos +
                                         sum(g['tn'] for g in report['groups'].values())/neg) if pos and neg else None
        reports.append(report)
    valid = all(r['equalized_odds_difference'] is not None for r in reports)
    points = [[r['bce'], r['equalized_odds_difference']] for r in reports]
    return dict(split='test', reports=reports, test_hv=float(HV(ref_point=np.array([1., 1.]))(np.array(points))) if valid else None,
                test_hv_reference=[1., 1.], mean_bce=float(np.mean([r['bce'] for r in reports])),
                metric_status='valid' if valid else 'undefined_group_condition', threshold=.5,
                test_forward_examples=len(labels)*len(logits), used_for_selection=False)


def checkpoint_hashes(checkpoint):
    checkpoint = Path(checkpoint)
    return {p.relative_to(checkpoint).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in checkpoint.rglob('*') if p.is_file()}


def score_checkpoint(checkpoint, output, *, test, expected_test_identity, expected_protocol_digest,
                     expected_data_identity, expected_training, evaluation_seeds, device='cpu'):
    arrays = test_inputs(test, expected_training['preferences'])
    if dataset_identity(test) != expected_test_identity:
        raise ValueError('Test data identity differs from frozen plan')
    if expected_training['seed'] not in evaluation_seeds or expected_training['epoch_completed'] < 1:
        raise ValueError('Selected final seed and completed checkpoint required')
    output = Path(output)
    if output.exists():
        raise FileExistsError('Never overwrite an existing test evaluation')
    models, _, _ = restore_checkpoint(checkpoint, expected_protocol_digest=expected_protocol_digest,
                                      expected_data_identity=expected_data_identity,
                                      expected_training=expected_training, device=device)
    arrays['logits'] = predict(models, test, arrays['preferences'], expected_training['batch_size'])
    report = metrics(arrays['logits'], arrays['labels'], arrays['sensitive'])
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output/'test.npz', **arrays)
    write_json(output/'test-metrics.json', report)
    metadata = dict(protocol_digest=expected_protocol_digest, training=expected_training,
                    test_identity=expected_test_identity, checkpoint_sha256=checkpoint_hashes(checkpoint),
                    device=str(device), evaluation_seeds=list(evaluation_seeds), used_for_selection=False,
                    artifact_sha256={name: hashlib.sha256((output/name).read_bytes()).hexdigest()
                                     for name in ['test.npz', 'test-metrics.json']})
    write_json(output/'COMPLETE.json', metadata)
    return report


def audit_test(output, checkpoint, *, test, expected_test_identity, expected_protocol_digest,
               expected_data_identity, expected_training, evaluation_seeds, device='cpu', portable=False):
    from scripts.audit_tabular_validation import _equal, hypervolume, recompute
    output = Path(output)
    expected = test_inputs(test, expected_training['preferences'])
    if dataset_identity(test) != expected_test_identity:
        raise ValueError('Test data identity mismatch')
    metadata = json.loads((output/'COMPLETE.json').read_text())
    for name, value in dict(protocol_digest=expected_protocol_digest, training=expected_training,
                            test_identity=expected_test_identity, checkpoint_sha256=checkpoint_hashes(checkpoint),
                            evaluation_seeds=list(evaluation_seeds), used_for_selection=False).items():
        _equal(metadata[name], value, name)
    if expected_training['seed'] not in evaluation_seeds or expected_training['epoch_completed'] < 1:
        raise ValueError('Final seed/checkpoint required')
    if set(metadata['artifact_sha256']) != {'test.npz', 'test-metrics.json'} or {p.name for p in output.iterdir()} != {'test.npz', 'test-metrics.json', 'COMPLETE.json'}:
        raise ValueError('Test artifact inventory mismatch')
    for name, wanted in metadata['artifact_sha256'].items():
        if hashlib.sha256((output/name).read_bytes()).hexdigest() != wanted:
            raise ValueError('Test artifact checksum mismatch')
    with np.load(output/'test.npz', allow_pickle=False) as saved:
        if set(saved.files) != set(expected) | {'logits'}:
            raise ValueError('Prediction fields mismatch')
        for name, value in expected.items():
            if saved[name].dtype != value.dtype or not np.array_equal(saved[name], value):
                raise ValueError(f'Test {name} mismatch')
        logits = saved['logits']
    if logits.dtype != np.float32 or logits.shape != (len(expected['preferences']), len(test.x)) or not np.isfinite(logits).all():
        raise ValueError('Complete finite float32 predictions required')
    reports = [recompute(z, expected['labels'], expected['sensitive']) for z in logits]
    valid = all(r['equalized_odds_difference'] is not None for r in reports)
    independent = dict(split='test', reports=reports,
                       test_hv=hypervolume([[r['bce'], r['equalized_odds_difference']] for r in reports]) if valid else None,
                       test_hv_reference=[1., 1.], mean_bce=float(np.mean([r['bce'] for r in reports])),
                       metric_status='valid' if valid else 'undefined_group_condition', threshold=.5,
                       test_forward_examples=logits.size, used_for_selection=False)
    _equal(json.loads((output/'test-metrics.json').read_text()), independent)
    models, _, _ = restore_checkpoint(checkpoint, expected_protocol_digest=expected_protocol_digest,
                                      expected_data_identity=expected_data_identity,
                                      expected_training=expected_training, device=device)
    replay = predict(models, test, expected['preferences'], expected_training['batch_size'])
    if portable:
        if not compare_logits(replay, logits)['passed']:
            raise ValueError('Portable prediction tolerance exceeded')
    elif not np.array_equal(replay, logits):
        raise ValueError('Same-device checkpoint predictions differ')
    return dict(status='test_evidence_validated', metric_recomputation='independent_numpy_counts_softplus_rectangle_hv',
                checkpoint_predictions='portable_tolerance' if portable else 'exact', device=str(device),
                prediction_comparison=compare_logits(replay, logits),
                max_absolute_logit_error=float(np.max(np.abs(replay.astype(float)-logits))),
                threshold_class_changes=int(np.count_nonzero((replay >= 0) != (logits >= 0))),
                prediction_count=int(logits.size), training_trajectory_verified=False)
