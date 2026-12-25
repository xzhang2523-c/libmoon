"""Recompute saved validation metrics without calling the production metric code.

This audits prediction evidence, not the provenance of model training. Expected
data and preferences must come from the caller's frozen protocol/data loader.
"""
import json
from pathlib import Path

import numpy as np


def _equal(actual, expected, path='metrics'):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f'{path}: field mismatch')
        for key, value in expected.items():
            _equal(actual[key], value, f'{path}.{key}')
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f'{path}: length mismatch')
        for i, value in enumerate(expected):
            _equal(actual[i], value, f'{path}[{i}]')
    elif isinstance(expected, float):
        if isinstance(actual, bool) or not isinstance(actual, (int, float)) or not np.isfinite(actual) or not np.isclose(actual, expected, rtol=1e-12, atol=1e-12):
            raise ValueError(f'{path}: numeric mismatch')
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError(f'{path}: value mismatch')


def recompute(logits, labels, groups):
    """Independent 2x2 counts and rate differences at logit threshold zero."""
    prediction = logits >= 0
    positive = labels == 1
    counts = {}; undefined = {}
    for g in (0, 1):
        mask = groups == g
        table = np.zeros((2, 2), dtype=np.int64)
        for y, predicted in zip(labels[mask], prediction[mask]):
            table[int(y), int(predicted)] += 1
        tn, fp, fn, tp = (int(v) for v in table.ravel())
        n = int(mask.sum()); pos = tp + fn; neg = tn + fp
        rates = dict(selection_rate=(tp + fp, n), true_positive_rate=(tp, pos),
                     false_positive_rate=(fp, neg), accuracy=(tp + tn, n))
        counts[str(g)] = dict(n=n, positives=pos, negatives=neg, tp=tp, fn=fn, fp=fp, tn=tn)
        for name, (numerator, denominator) in rates.items():
            counts[str(g)][name] = numerator / denominator if denominator else None
            if not denominator:
                undefined[f'groups.{g}.{name}'] = 'zero denominator'
    differences = {}
    for key, rate in [('demographic_parity_difference', 'selection_rate'),
                      ('true_positive_rate_difference', 'true_positive_rate'),
                      ('false_positive_rate_difference', 'false_positive_rate')]:
        a, b = counts['0'][rate], counts['1'][rate]
        differences[key] = abs(a-b) if a is not None and b is not None else None
        if differences[key] is None:
            undefined[key] = f'{rate} is undefined for at least one group'
    gaps = [differences['true_positive_rate_difference'], differences['false_positive_rate_difference']]
    eo = max(gaps) if None not in gaps else None
    if eo is None:
        undefined['equalized_odds_difference'] = 'requires both TPR and FPR differences'
    positives = int(positive.sum()); negatives = len(labels)-positives
    balanced = .5*(sum(v['tp'] for v in counts.values())/positives +
                    sum(v['tn'] for v in counts.values())/negatives) if positives and negatives else None
    # Stable softplus identity, independent of production logaddexp expression.
    z = logits.astype(np.float64)
    bce = float(np.mean(np.maximum(z, 0)-labels*z+np.log1p(np.exp(-np.abs(z)))))
    return dict(n=len(labels), threshold=.5, positive_label=1,
                accuracy=float(np.count_nonzero(prediction == positive)/len(labels)), groups=counts,
                **differences, equalized_odds_difference=eo, undefined=undefined,
                bce=bce, balanced_accuracy=balanced)


def hypervolume(points):
    """Union of rectangles to (1,1), integrated over sorted x intervals."""
    points = np.asarray(points, dtype=float)
    points = points[(points[:, 0] < 1) & (points[:, 1] < 1)]
    if not len(points):
        return 0.
    xs = np.unique(np.r_[points[:, 0], 1.])
    return float(sum((right-left)*(1-np.min(points[points[:, 0] <= left, 1]))
                     for left, right in zip(xs[:-1], xs[1:])))


def audit_validation(folder, *, expected_dataset, expected_preferences):
    """Audit one epoch's NPZ and JSON against independently supplied identities."""
    if expected_dataset.split != 'val':
        raise ValueError('Only validation evidence is accepted')
    folder = Path(folder)
    expected = dict(labels=expected_dataset.y.detach().cpu().numpy(),
                    sensitive=expected_dataset.s.detach().cpu().numpy(),
                    row_indices=np.asarray(expected_dataset.row_indices),
                    preferences=np.asarray(expected_preferences, dtype=np.float32))
    n = len(expected['labels']); prefs = expected['preferences']
    if n == 0 or expected['labels'].shape != (n,) or expected['sensitive'].shape != (n,) or expected['row_indices'].shape != (n,):
        raise ValueError('Nonempty aligned one-dimensional identities required')
    if not np.isin(expected['labels'], [0, 1]).all() or not np.isin(expected['sensitive'], [0, 1]).all():
        raise ValueError('Binary labels and groups required')
    if len(np.unique(expected['row_indices'])) != n:
        raise ValueError('Duplicate validation rows')
    if prefs.ndim != 2 or prefs.shape[1] != 2 or not len(prefs) or not np.isfinite(prefs).all() or np.any(prefs <= 0) or not np.allclose(prefs.sum(1), 1):
        raise ValueError('Positive simplex preferences required')
    with np.load(folder/'validation.npz', allow_pickle=False) as saved:
        if set(saved.files) != set(expected) | {'logits'}:
            raise ValueError('Validation artifact fields mismatch')
        for key, value in expected.items():
            if saved[key].dtype != value.dtype or not np.array_equal(saved[key], value):
                raise ValueError(f'Validation {key} identity mismatch')
        logits = saved['logits']
    if logits.dtype != np.float32 or logits.shape != (len(prefs), n) or not np.isfinite(logits).all():
        raise ValueError('Finite float32 logits with complete preference and row coverage required')
    reports = [recompute(z, expected['labels'], expected['sensitive']) for z in logits]
    valid = all(r['equalized_odds_difference'] is not None for r in reports)
    hv = hypervolume([[r['bce'], r['equalized_odds_difference']] for r in reports]) if valid else None
    metrics = dict(split='val', reports=reports, selection_hv=hv,
                   mean_bce=float(np.mean([r['bce'] for r in reports])),
                   selection_status='valid' if valid else 'undefined_group_condition',
                   selection_hv_reference=[1., 1.], threshold=.5,
                   validation_forward_examples=n*len(prefs))
    _equal(json.loads((folder/'validation-metrics.json').read_text(encoding='utf-8')), metrics)
    return dict(status='validated', rows=n, preference_count=len(prefs),
                selection_hv=hv, mean_bce=metrics['mean_bce'],
                scope='saved_predictions_and_metrics_only')
