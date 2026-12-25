"""Shared float32 tabular-logit comparison, with explicit downstream diagnostics."""
import numpy as np

POLICY_ID = 'tabular-float32-v1'
LOGIT_RTOL = 1e-5
LOGIT_ATOL = 1e-5


def compare_logits(actual, reference, *, threshold=0.5):
    """Compare equal-shaped finite arrays; reference defines the relative scale.

    Numeric agreement does not certify identical decisions. Label changes and
    probability error are reported separately, even when the numeric check passes.
    """
    a, b = np.asarray(actual, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Predictions must have matching nonempty finite shapes')
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError('threshold must be between zero and one')
    error = np.abs(a - b)
    limit = LOGIT_ATOL + LOGIT_RTOL * np.abs(b)
    boundary = np.log(threshold / (1 - threshold))
    probability = lambda x: np.exp(-np.logaddexp(0., -x))
    return dict(policy=POLICY_ID, rtol=LOGIT_RTOL, atol=LOGIT_ATOL,
                passed=bool((error <= limit).all()), count=int(a.size),
                exceeded=int((error > limit).sum()), max_abs=float(error.max()),
                mean_abs=float(error.mean()), max_ratio=float((error / limit).max()),
                max_probability_error=float(np.abs(probability(a) - probability(b)).max()),
                threshold=float(threshold),
                label_changes=int(np.count_nonzero((a >= boundary) != (b >= boundary))))


def assert_logits_close(actual, reference, *, threshold=0.5):
    report = compare_logits(actual, reference, threshold=threshold)
    if not report['passed']:
        raise AssertionError(f'Prediction comparison failed: {report}')
    return report
