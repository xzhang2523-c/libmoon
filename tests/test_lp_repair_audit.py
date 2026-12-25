"""Fail-closed checks for the repair evidence reader; no training or GPU required."""
import json

import numpy as np
import pytest

from scripts.audit_lp_repair_validation import array_difference, audit, compare, control_pairs, sha


@pytest.mark.parametrize('actual', [
    {'hv': 1.0, 'ray': [0.1, 0.2]},
    {'hv': 0.0},
    {'hv': 0.0, 'ray': [0.1, 0.3]},
    {'hv': 0.0, 'ray': [0.1, float('nan')]},
])
def test_changed_metrics_are_rejected(actual):
    with pytest.raises((ValueError, AssertionError)):
        compare(actual, {'hv': 0.0, 'ray': [0.1, 0.2]})


def test_nested_metric_metadata_is_checked():
    with pytest.raises(ValueError):
        compare({'ray': {'status': 'reported'}}, {'ray': {'status': 'undefined'}})


def test_frozen_source_tampering_is_rejected_before_loading(tmp_path):
    source = tmp_path/'frozen.py'
    source.write_text('original')
    (tmp_path/'manifest.json').write_text(json.dumps({'frozen.py': sha(source)}))
    source.write_text('changed')
    with pytest.raises(ValueError, match='Frozen input changed'):
        audit(tmp_path)


def test_original_evidence_tampering_is_rejected(tmp_path):
    (tmp_path/'manifest.json').write_text('{}')
    original = tmp_path/'old-result.json'
    original.write_text('original')
    study = {'original_root': str(tmp_path),
             'original_identity': {'old-result.json': sha(original)}}
    (tmp_path/'study.json').write_text(json.dumps(study))
    original.write_text('changed')
    with pytest.raises(ValueError, match='Original evidence changed'):
        audit(tmp_path)


def test_pair_difference_reports_real_changes():
    result = array_difference(np.array([1., 2.]), np.array([1., 4.]))
    assert result['max_absolute_difference'] == 2.
    assert result['root_mean_square_difference'] == pytest.approx(2**.5)
    assert not result['exactly_equal']


def test_pair_broadcasting_is_rejected():
    with pytest.raises(ValueError, match='shapes'):
        array_difference(np.ones((2, 1)), np.ones((2, 2)))


def test_pending_pair_does_not_open_unfinished_outputs(tmp_path):
    base = dict(role='control', task='dtlz1-m5', method='pmgda', seed=410, learning_rate=.01)
    jobs = [dict(base, name='off', lp_scaling=False), dict(base, name='on', lp_scaling=True)]
    assert control_pairs(tmp_path, jobs, [dict(name='off', status='completed')])[0]['status']=='pending'


def test_failed_pair_is_preserved(tmp_path):
    base = dict(role='control', task='dtlz1-m5', method='pmgda', seed=410, learning_rate=.01)
    jobs = [dict(base, name='off', lp_scaling=False), dict(base, name='on', lp_scaling=True)]
    rows = [dict(name='off', status='algorithm_error'), dict(name='on', status='completed')]
    assert control_pairs(tmp_path, jobs, rows)[0]['status']=='incomplete_pair'


def test_complete_pair_compares_trajectory_endpoint_and_metrics(tmp_path):
    base = dict(role='control', task='dtlz1-m5', method='pmgda', seed=410, learning_rate=.01)
    jobs = [dict(base, name='off', lp_scaling=False), dict(base, name='on', lp_scaling=True)]
    rows = []
    for name, value in [('off', 1.), ('on', 2.)]:
        folder = tmp_path/'runs'/name
        folder.mkdir(parents=True)
        a = np.full((2, 3), value)
        np.savez(folder/'trajectory.npz', evaluated_x=a, evaluated_y=a)
        np.savez(folder/'raw-endpoint.npz', x=a, y=a)
        rows.append(dict(name=name, status='completed', hv=value, igd_plus=3-value))
    pair = control_pairs(tmp_path, jobs, rows)[0]
    assert pair['status']=='compared'
    assert pair['on_minus_off']=={'hv': 1., 'igd_plus': -1.}
    assert pair['trajectory']['evaluated_y']['max_absolute_difference']==1.
    assert pair['endpoint']['x']['max_absolute_difference']==1.
