import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.audit_tabular_validation import audit_validation, hypervolume
from scripts.tabular_validation import evaluate_validation


class FixedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, preference):
        return {'logits': x[:, 0]+self.anchor*0+(preference[0]-.5)*2}


def evidence(folder, missing=False):
    dataset = SimpleNamespace(split='val', x=torch.tensor([[0.], [2.], [-2.], [1.], [-1.]]),
                              y=torch.tensor([0, 1, 0, 1, 1]), s=torch.tensor([0, 0, 1, 1, 1]),
                              row_indices=np.arange(5)+100)
    if missing:
        dataset.s = torch.zeros(5, dtype=torch.int64)
    prefs = [[.2, .8], [.5, .5], [.8, .2]]
    result = evaluate_validation([FixedModel()], dataset, prefs, batch_size=2)
    arrays = {k: result.pop(k) for k in ['logits', 'labels', 'sensitive', 'row_indices', 'preferences']}
    np.savez_compressed(folder/'validation.npz', **arrays)
    (folder/'validation-metrics.json').write_text(json.dumps(result), encoding='utf-8')
    return dataset, prefs, arrays, result


@pytest.mark.parametrize('missing', [False, True])
def test_independent_recomputation_including_undefined_conditions(tmp_path, missing):
    data, prefs, _, metrics = evidence(tmp_path, missing)
    report = audit_validation(tmp_path, expected_dataset=data, expected_preferences=prefs)
    assert report['status'] == 'validated'
    assert report['selection_hv'] == pytest.approx(metrics['selection_hv']) if not missing else report['selection_hv'] is None


@pytest.mark.parametrize('field', ['labels', 'sensitive', 'row_indices', 'preferences', 'logits', 'nan'])
def test_changed_raw_evidence_rejected(tmp_path, field):
    data, prefs, arrays, _ = evidence(tmp_path)
    if field in {'logits', 'nan'}:
        arrays['logits'][0, 0] = 10 if field == 'logits' else np.nan
    elif field == 'preferences':
        arrays[field] = arrays[field][::-1]
    elif field == 'row_indices':
        arrays[field][0] += 999
    else:
        arrays[field][0] = 1-arrays[field][0]
    np.savez_compressed(tmp_path/'validation.npz', **arrays)
    with pytest.raises(ValueError):
        audit_validation(tmp_path, expected_dataset=data, expected_preferences=prefs)


@pytest.mark.parametrize('field', ['bce', 'confusion', 'hv', 'balanced', 'cost', 'extra', 'null'])
def test_changed_metrics_rejected_without_trusting_checksums(tmp_path, field):
    data, prefs, _, metrics = evidence(tmp_path)
    if field == 'bce': metrics['reports'][0]['bce'] += .01
    elif field == 'confusion': metrics['reports'][0]['groups']['0']['tp'] += 1
    elif field == 'hv': metrics['selection_hv'] += .01
    elif field == 'balanced': metrics['reports'][0]['balanced_accuracy'] += .01
    elif field == 'cost': metrics['validation_forward_examples'] -= 1
    elif field == 'extra': metrics['extra'] = 1
    else: metrics['reports'][0]['equalized_odds_difference'] = None
    (tmp_path/'validation-metrics.json').write_text(json.dumps(metrics), encoding='utf-8')
    with pytest.raises(ValueError):
        audit_validation(tmp_path, expected_dataset=data, expected_preferences=prefs)


def test_hand_computed_union_hv_with_dominated_duplicate_and_outside_points():
    points = [[.2, .8], [.5, .3], [.6, .6], [.2, .8], [1.2, .1], [.1, 1.2]]
    assert hypervolume(points) == pytest.approx(.3*.2+.5*.7)


def test_does_not_accept_test_split(tmp_path):
    data, prefs, _, _ = evidence(tmp_path)
    data.split = 'test'
    with pytest.raises(ValueError, match='Only validation'):
        audit_validation(tmp_path, expected_dataset=data, expected_preferences=prefs)
