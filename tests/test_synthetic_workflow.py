"""User-facing result semantics and saved-file replay, including real CUDA runs."""
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest
import torch


@pytest.fixture(scope='module')
def workflow():
    return runpy.run_path(str(Path(__file__).resolve().parents[1] / 'examples/synthetic_workflow.py'))


@pytest.mark.parametrize('method', ['tche', 'epo', 'pmgda', 'mgda'])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_saved_solver_semantics_and_independent_ray_geometry(workflow, tmp_path, method, device):
    path = tmp_path / 'result.npz'
    report = workflow['run_workflow'](path, method=method, epochs=2, device=device)
    assert report == workflow['verify_result'](path)
    assert report['termination']['meaning'] == 'update_budget_exhausted'
    assert report['termination']['iterations'] == 2
    assert report['pareto_optimality'] == 'not_certified'
    with np.load(path, allow_pickle=False) as a:
        assert str(a['device']) == device
        p, y = a['prefs'].astype(float), a['y'].astype(float)
        if method in ('tche', 'mgda'):
            assert report['preference']['status'] == 'not_applicable'
            assert 'angle_degrees' not in report['preference']
        else:
            errors = report['preference']
            assert report['preference_meaning'] == 'positive_target_ray'
            angles = np.abs(np.degrees(np.arctan2(y[:, 1], y[:, 0]) - np.arctan2(p[:, 1], p[:, 0])))
            np.testing.assert_allclose(errors['angle_degrees'], angles, atol=1e-12)
            if method == 'epo':
                prob = y / p
                prob /= prob.sum(axis=1, keepdims=True)
                residual = (prob * np.log(2 * prob)).sum(axis=1)
            else:
                # Independent 2D cross-product formula for distance to the ray.
                residual = np.abs(y[:, 0] * p[:, 1] - y[:, 1] * p[:, 0]) / np.linalg.norm(p, axis=1)
            assert errors['within_native_tolerance'] == (residual <= errors['native_tolerance']).tolist()


def test_step_stagnation_is_reported_separately_from_optimality(workflow, tmp_path):
    report = workflow['run_workflow'](tmp_path/'stop.npz', method='epo', epochs=4, tol=10.)
    assert report['termination']['reason'] == 'step_tolerance'
    assert report['termination']['iterations'] == 1
    assert report['termination']['meaning'] == 'projected_step_stagnation'
    assert report['pareto_optimality'] == 'not_certified'


@pytest.fixture
def saved_result(workflow, tmp_path):
    path = tmp_path/'result.npz'
    workflow['run_workflow'](path, method='epo', epochs=2)
    return path


@pytest.mark.parametrize('damage', ['objectives', 'report', 'meaning', 'stop'])
def test_replay_rejects_inconsistent_evidence(workflow, saved_result, damage):
    with np.load(saved_result, allow_pickle=False) as a:
        values = dict(a)
    if damage == 'objectives':
        values['y'] = values['y'] + .1
    elif damage == 'report':
        report = json.loads(str(values['report_json']))
        report['preference']['satisfied_points'] = 999
        values['report_json'] = json.dumps(report)
    elif damage == 'meaning':
        metadata = json.loads(str(values['metadata_json']))
        metadata['preference_meaning'] = 'scalarization_weights'
        values['metadata_json'] = json.dumps(metadata)
    else:
        values['stop_reason'] = 'step_tolerance'  # no tolerance was enabled
    np.savez(saved_result, **values)
    with pytest.raises((ValueError, AssertionError)):
        workflow['verify_result'](saved_result)


def test_cli_verify_needs_no_optimizer_or_cuda(workflow, saved_result, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError('Replay must not run optimization or query CUDA')
    monkeypatch.setattr(sys, 'argv', ['synthetic_workflow.py', '--verify', str(saved_result)])
    monkeypatch.setattr(torch.cuda, 'is_available', forbidden)
    monkeypatch.setitem(workflow['main'].__globals__, 'run_workflow', forbidden)
    workflow['main']()
    assert 'Verified saved objectives, feasibility and diagnostics' in capsys.readouterr().out
