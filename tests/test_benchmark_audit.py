import hashlib
import json
import zipfile

import numpy as np
import pytest

from scripts.audit_vlmop1 import audit, check_source_archive, independent_metrics


@pytest.fixture
def saved_run(tmp_path):
    config = dict(methods=['grad_ls'], seeds=[0], steps=1, solutions=4, n_var=3,
                  checkpoint_interval=1, reference_points=101, hv_reference=[1.1, 1.1],
                  source_sha256={})
    (tmp_path / 'config.json').write_text(json.dumps(config))
    folder = tmp_path / 'runs/grad_ls/seed-0'
    folder.mkdir(parents=True)
    x = np.random.default_rng(0).uniform(-1, 1, (4, 3)).astype(np.float32)
    shift = 1 / np.sqrt(3)
    y = np.column_stack((((x - shift) ** 2).sum(axis=1), ((x + shift) ** 2).sum(axis=1))) / 4
    metrics = independent_metrics(y, 101, [1.1, 1.1])
    x64 = x.astype(np.float64)
    distance = np.linalg.norm(x64 - np.clip(x64.mean(axis=1), -shift, shift)[:, None], axis=1).mean()
    record = dict(method='grad_ls', seed=0, status='ok', completed_steps=1, train_seconds=1,
                  config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                  metrics=dict(metrics, ps_distance=float(distance)),
                  history=[dict(step=step, **metrics) for step in (0, 1)])
    (folder / 'result.json').write_text(json.dumps(record))
    np.savez(folder / 'solutions.npz', x=x, y=y, x_initial=x, objective_history=y[None])
    return tmp_path, folder


def test_independent_hv_handles_dominated_duplicate_and_outside_points():
    metrics = independent_metrics([[0, 1], [1, 0], [1, 1], [0, 1], [2, -1]], 101, [1.1, 1.1])
    assert metrics['hv'] == pytest.approx(0.21)
    assert metrics['nondominated_unique'] == 3
    assert metrics['gd'] > 0


def test_saved_evidence_and_manifest(saved_run):
    root, _ = saved_run
    result = audit(root, require_current_source=True)
    assert result['successful'] == 1 and result['missing'] == []
    assert 'runs/grad_ls/seed-0/solutions.npz' in result['files_sha256']


@pytest.mark.parametrize('field', ['x', 'x_initial', 'objective_history'])
def test_audit_rejects_decision_or_history_corruption(saved_run, field):
    root, folder = saved_run
    path = folder / 'solutions.npz'
    with np.load(path) as raw:
        arrays = {name: raw[name].copy() for name in raw.files}
    arrays[field].flat[0] += 0.01
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match='mismatch'):
        audit(root)


def test_audit_rejects_pareto_distance_corruption(saved_run):
    root, folder = saved_run
    path = folder / 'result.json'
    record = json.loads(path.read_text())
    record['metrics']['ps_distance'] += 0.1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='Pareto-set distance mismatch'):
        audit(root)


@pytest.mark.parametrize('contents', [None, b'changed source'])
def test_source_archive_rejects_missing_or_modified_files(tmp_path, contents):
    archive = tmp_path / 'source.zip'
    with zipfile.ZipFile(archive, 'w') as stream:
        if contents is not None:
            stream.writestr('libmoon/example.py', contents)
    with pytest.raises(ValueError, match='Archived source'):
        check_source_archive(archive, {'libmoon/example.py': hashlib.sha256(b'original source').hexdigest()})


def test_source_archive_preserves_exact_line_endings(tmp_path):
    original = b'first\r\nsecond\n'
    archive = tmp_path / 'source.zip'
    with zipfile.ZipFile(archive, 'w') as stream:
        stream.writestr('libmoon/example.py', original)
    result = check_source_archive(archive, {'libmoon/example.py': hashlib.sha256(original).hexdigest()})
    assert result['checked_files'] == 1 and result['all_source_hashes_match']
