import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.audit_tabular_checkpoint import audit_checkpoint_predictions
from scripts.audit_tabular_validation import audit_validation
from scripts.tabular_trial import run_trial
from scripts.tabular_validation import evaluate_validation
from scripts.tabular_checkpoint import dataset_identity, restore_checkpoint


@pytest.fixture
def case(tmp_path, request):
    scheme = getattr(request, 'param', 'preference_conditioned')
    config = json.loads((Path(__file__).resolve().parents[1]/'docs/evaluation_protocol.json').read_text())['tabular']
    config.update(device='cpu', batch_size=3, max_development_epochs=1)
    generator = torch.Generator().manual_seed(991)
    train = SimpleNamespace(split='train', x=torch.randn(8, 3, generator=generator),
                            y=torch.tensor([0, 1]*4), s=torch.tensor([0, 0, 1, 1]*2),
                            row_indices=np.arange(8), feature_names=['a', 'b', 'c'])
    val = copy.copy(train); val.split = 'val'; val.row_indices = np.arange(8)+100
    val.x = torch.randn(8, 3, generator=generator)
    result = run_trial(train, val, dataset_name='credit', scheme=scheme, seed=73,
                       learning_rate=.001, config=config, folder=tmp_path/'trial',
                       phase='calibration', protocol_digest='fixture-protocol')
    assert result['status'] == 'completed'
    expected = dict(seed=73, epoch_completed=1, batch_size=3, scheme=scheme,
                    preferences=[[p, 1-p] for p in config['preference_first_coordinates']], learning_rate=.001)
    return tmp_path/'trial/epoch-001', train, val, expected


def audit(case):
    folder, train, val, expected = case
    return audit_checkpoint_predictions(folder, train=train, validation=val,
                                        expected_protocol_digest='fixture-protocol', expected_training=expected)


@pytest.mark.parametrize('case', ['preference_conditioned', 'independent_fixed_preference_bank'], indirect=True)
def test_complete_bank_replays_exact_logits_with_partial_last_batch(case):
    report = audit(case)
    assert report['model_count'] == (1 if case[3]['scheme'] == 'preference_conditioned' else 11)
    assert report['prediction_count'] == 88
    assert report['max_absolute_logit_error'] == 0 and report['threshold_class_changes'] == 0
    assert report['training_trajectory_verified'] is False


def test_self_consistent_fabricated_predictions_pass_metrics_but_fail_checkpoint(case):
    folder, train, val, expected = case
    models, _, _ = restore_checkpoint(folder/'checkpoint', expected_protocol_digest='fixture-protocol',
                                      expected_data_identity={'train': dataset_identity(train), 'val': dataset_identity(val)},
                                      expected_training=expected)
    # Recompute an entirely consistent metrics/NPZ pair using altered weights.
    with torch.no_grad():
        for p in models[0].parameters(): p.add_(.1)
    altered = evaluate_validation(models, val, expected['preferences'], batch_size=3)
    arrays = {key: altered.pop(key) for key in ['logits', 'labels', 'sensitive', 'row_indices', 'preferences']}
    np.savez_compressed(folder/'validation.npz', **arrays)
    (folder/'validation-metrics.json').write_text(json.dumps(altered))
    assert audit_validation(folder, expected_dataset=val, expected_preferences=expected['preferences'])['status'] == 'validated'
    with pytest.raises(ValueError, match='Checkpoint logits mismatch'):
        audit(case)


@pytest.mark.parametrize('change', ['feature_values', 'feature_order', 'epoch', 'seed', 'batch', 'learning_rate', 'test_split', 'missing_marker'])
def test_mismatched_identity_or_incomplete_checkpoint_rejected(case, change):
    folder, train, val, expected = case
    if change == 'feature_values': val.x = val.x+.01
    elif change == 'feature_order': val.feature_names = ['c', 'b', 'a']
    elif change == 'epoch': expected['epoch_completed'] = 2
    elif change == 'seed': expected['seed'] = 74
    elif change == 'batch': expected['batch_size'] = 2
    elif change == 'learning_rate': expected['learning_rate'] = .003
    elif change == 'test_split': val.split = 'test'
    else: (folder/'checkpoint/COMPLETE.json').unlink()
    with pytest.raises(ValueError): audit(case)
