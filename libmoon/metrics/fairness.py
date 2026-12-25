"""Binary group disparities from hard predictions, separate from training surrogates.

Rates follow the definitions in Fairlearn's common fairness metrics guide.
An absent group or class has an undefined rate (None), never an assumed zero.
Only labels and sensitive groups encoded as 0/1 are supported.
"""
import math

import numpy as np
import torch


def _vector(value, name):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f'{name} must be a nonempty one-dimensional array')
    if array.dtype.kind not in 'biuf' or not np.isfinite(array).all():
        raise ValueError(f'{name} must contain finite real numbers')
    return array


def binary_fairness_report(logits, labels, sensitive, *, threshold=0.5):
    """Return a JSON-safe report for one binary classifier on one data split.

    Predictions are positive when logit >= log(threshold / (1-threshold)).
    The probability threshold must be strictly between 0 and 1. Comparing in
    logit space avoids sigmoid saturation. Label 1 is the positive class, which
    is not necessarily a favorable outcome. Gaps are absolute, not signed.
    Equalized odds is max(TPR gap, FPR gap), undefined if either is undefined.
    No sample weights, threshold fitting, or multi-group reduction is performed.
    """
    logits = _vector(logits, 'logits')
    labels = _vector(labels, 'labels')
    sensitive = _vector(sensitive, 'sensitive')
    if logits.shape != labels.shape or logits.shape != sensitive.shape:
        raise ValueError('logits, labels and sensitive must have matching shapes')
    if not np.isin(labels, [0, 1]).all() or not np.isin(sensitive, [0, 1]).all():
        raise ValueError('labels and sensitive must be encoded as 0 or 1')
    if not isinstance(threshold, (int, float, np.integer, np.floating)) or not 0 < threshold < 1:
        raise ValueError('threshold must be a finite scalar strictly between 0 and 1')
    threshold = float(threshold)
    prediction = logits.astype(np.float64) >= math.log(threshold / (1 - threshold))
    positive = labels == 1

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    groups = {}
    undefined = {}
    for group in (0, 1):
        mask = sensitive == group
        tp = int(np.count_nonzero(mask & positive & prediction))
        fn = int(np.count_nonzero(mask & positive & ~prediction))
        fp = int(np.count_nonzero(mask & ~positive & prediction))
        tn = int(np.count_nonzero(mask & ~positive & ~prediction))
        n = tp + fn + fp + tn
        groups[str(group)] = dict(n=n, positives=tp + fn, negatives=fp + tn,
                                 tp=tp, fn=fn, fp=fp, tn=tn,
                                 selection_rate=ratio(tp + fp, n),
                                 true_positive_rate=ratio(tp, tp + fn),
                                 false_positive_rate=ratio(fp, fp + tn),
                                 accuracy=ratio(tp + tn, n))
        for key, denominator in [('selection_rate', n), ('accuracy', n),
                                 ('true_positive_rate', tp + fn), ('false_positive_rate', fp + tn)]:
            if not denominator:
                undefined[f'groups.{group}.{key}'] = 'zero denominator'

    def gap(name, rate):
        values = [groups[str(group)][rate] for group in (0, 1)]
        if any(value is None for value in values):
            undefined[name] = f'{rate} is undefined for at least one group'
            return None
        return abs(values[0] - values[1])

    dp = gap('demographic_parity_difference', 'selection_rate')
    tpr = gap('true_positive_rate_difference', 'true_positive_rate')
    fpr = gap('false_positive_rate_difference', 'false_positive_rate')
    eo = max(tpr, fpr) if tpr is not None and fpr is not None else None
    if eo is None:
        undefined['equalized_odds_difference'] = 'requires both TPR and FPR differences'
    return dict(n=len(labels), threshold=threshold, positive_label=1,
                accuracy=float(np.mean(prediction == positive)), groups=groups,
                demographic_parity_difference=dp, true_positive_rate_difference=tpr,
                false_positive_rate_difference=fpr, equalized_odds_difference=eo,
                undefined=undefined)
