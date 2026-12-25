import json
import math

import numpy as np
import pytest
import torch
from sklearn.metrics import confusion_matrix

from libmoon.metrics import binary_fairness_report
from libmoon.problem.mtl.objectives import DDPHyperbolicTangentRelaxation, DEOHyperbolicTangentRelaxation


def test_analytic_rates_and_independent_confusion_matrices():
    labels = np.array([1, 1, 0, 0, 1, 1, 0, 0, 0, 0])
    predictions = np.array([1, 0, 1, 0, 1, 1, 1, 0, 0, 0])
    sensitive = np.array([0] * 4 + [1] * 6)
    report = binary_fairness_report(predictions * 2 - 1, labels, sensitive)
    assert report['demographic_parity_difference'] == 0
    assert report['true_positive_rate_difference'] == .5
    assert report['false_positive_rate_difference'] == .25
    assert report['equalized_odds_difference'] == .5
    assert report['accuracy'] == .7
    assert report['undefined'] == {}
    for group in (0, 1):
        tn, fp, fn, tp = confusion_matrix(labels[sensitive == group], predictions[sensitive == group], labels=[0, 1]).ravel()
        actual = report['groups'][str(group)]
        assert (actual['tn'], actual['fp'], actual['fn'], actual['tp']) == (tn, fp, fn, tp)
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_legacy_surrogate_is_not_a_group_conditional_gap():
    logits = torch.zeros(10)
    labels = torch.ones(10)
    sensitive = torch.tensor([0] * 4 + [1] * 6)
    for objective in (DDPHyperbolicTangentRelaxation(), DEOHyperbolicTangentRelaxation()):
        value = objective(logits, labels=labels, sensible_attribute=sensitive)
        assert value.item() == pytest.approx(math.tanh(.5) * .2)
    report = binary_fairness_report(logits, labels, sensitive)
    assert report['demographic_parity_difference'] == 0
    assert report['true_positive_rate_difference'] == 0
    assert report['false_positive_rate_difference'] is None
    assert report['equalized_odds_difference'] is None


@pytest.mark.parametrize('labels,sensitive,undefined_gap', [
    ([0, 1], [0, 0], 'demographic_parity_difference'),
    ([0, 0, 0, 1], [0, 0, 1, 1], 'true_positive_rate_difference'),
    ([1, 1, 0, 1], [0, 0, 1, 1], 'false_positive_rate_difference'),
])
def test_missing_denominators_are_null_not_zero(labels, sensitive, undefined_gap):
    report = binary_fairness_report(np.ones(len(labels)), labels, sensitive)
    assert report[undefined_gap] is None
    assert undefined_gap in report['undefined']
    assert report['equalized_odds_difference'] is None
    json.dumps(report, allow_nan=False)


def test_threshold_ties_and_extreme_logits():
    threshold = .8
    edge = math.log(threshold / (1 - threshold))
    report = binary_fairness_report([-1e300, edge, 1e300, edge - 1e-8], [0, 1, 1, 0], [0, 0, 1, 1], threshold=threshold)
    assert report['accuracy'] == 1
    assert report['equalized_odds_difference'] == 0
    assert binary_fairness_report([0, 0], [1, 1], [0, 1])['accuracy'] == 1


def test_permutation_and_group_label_symmetry():
    logits = np.array([2., -3., 4., -.5, 1., -1.])
    labels = np.array([1, 1, 0, 1, 0, 0])
    groups = np.array([0, 1, 1, 0, 1, 0])
    report = binary_fairness_report(logits, labels, groups)
    permutation = [3, 0, 5, 2, 1, 4]
    assert report == binary_fairness_report(logits[permutation], labels[permutation], groups[permutation])
    swapped = binary_fairness_report(logits, labels, 1 - groups)
    assert swapped['groups']['0'] == report['groups']['1']
    for name in ['demographic_parity_difference', 'true_positive_rate_difference', 'false_positive_rate_difference', 'equalized_odds_difference']:
        assert swapped[name] == report[name]


@pytest.mark.parametrize('kwargs', [
    dict(logits=[]), dict(logits=[[0, 1]]), dict(logits=[0]), dict(logits=[0, np.nan]),
    dict(logits=[0, np.inf]), dict(logits=[0j, 1j]), dict(labels=[0, 2]),
    dict(labels=[.5, 1]), dict(sensitive=[0, -1]), dict(sensitive=[0, np.nan]),
    dict(threshold=0), dict(threshold=1), dict(threshold=np.nan), dict(threshold=np.inf),
])
def test_invalid_inputs_are_rejected(kwargs):
    arguments = dict(logits=[0, 1], labels=[0, 1], sensitive=[0, 1])
    arguments.update(kwargs)
    with pytest.raises(ValueError):
        binary_fairness_report(**arguments)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is unavailable in this PyTorch environment')
def test_cuda_tensor_inputs_match_cpu_without_retaining_gradients():
    logits = torch.tensor([-1., 2., 3., -4.], device='cuda', requires_grad=True)
    labels = torch.tensor([0, 1, 0, 1], device='cuda')
    sensitive = torch.tensor([0, 0, 1, 1], device='cuda')
    assert binary_fairness_report(logits, labels, sensitive) == binary_fairness_report(logits.detach().cpu(), labels.cpu(), sensitive.cpu())
    assert logits.grad is None
