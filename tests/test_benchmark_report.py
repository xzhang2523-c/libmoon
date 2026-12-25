import json

import numpy as np
import pytest

from scripts.benchmark_vlmop1 import analytic_front, config_digest, metrics, write_json
from scripts.report_vlmop1 import aggregate


@pytest.fixture
def interrupted_benchmark(tmp_path):
    config = dict(methods=['grad_ls', 'psl_ls'], seeds=[0, 1],
                  reference_points=101, hv_reference=[1.1, 1.1])
    write_json(tmp_path / 'config.json', config)
    folder = tmp_path / 'runs' / 'grad_ls' / 'seed-0'
    result = dict(method='grad_ls', seed=0, status='ok', config_sha256=config_digest(config),
                  train_seconds=1.0, metrics=dict(metrics(analytic_front(4), analytic_front(101),
                                                       config['hv_reference']), ps_distance=0.0))
    write_json(folder / 'result.json', result)
    np.savez(folder / 'solutions.npz', y=analytic_front(4))
    return tmp_path


def test_report_requires_explicit_partial_mode(interrupted_benchmark):
    with pytest.raises(ValueError, match='Incomplete benchmark'):
        aggregate(interrupted_benchmark)


def test_partial_report_does_not_score_survivors_or_mark_missing_as_failed(interrupted_benchmark):
    _, records, rows = aggregate(interrupted_benchmark, allow_incomplete=True)
    assert len(records) == 1
    assert rows[0]['passed'] == 1 and rows[0]['expected'] == 2
    assert rows[0]['missing_seeds'] == [1]
    assert rows[1]['missing_seeds'] == [0, 1]
    for row in rows:
        assert row['hv_mean'] is None and row['igd_mean'] is None
        assert row['failures'] == []


def test_partial_report_retains_explicit_failures(interrupted_benchmark):
    folder = interrupted_benchmark / 'runs' / 'grad_ls'
    record = json.loads((folder / 'seed-0' / 'result.json').read_text())
    record.update(seed=1, status='failed', error='Recorded numerical failure')
    record.pop('metrics')
    write_json(folder / 'seed-1' / 'result.json', record)
    _, records, rows = aggregate(interrupted_benchmark, allow_incomplete=True)
    assert len(records) == 2
    assert rows[0]['missing_seeds'] == [] and rows[0]['hv_mean'] is None
    assert rows[0]['failures'] == [{'seed': 1, 'error': 'Recorded numerical failure'}]


def test_partial_report_still_rejects_tampered_metrics(interrupted_benchmark):
    path = interrupted_benchmark / 'runs' / 'grad_ls' / 'seed-0' / 'result.json'
    result = json.loads(path.read_text())
    result['metrics']['hv'] = 999.0
    write_json(path, result)
    with pytest.raises(ValueError, match='does not match raw objectives'):
        aggregate(interrupted_benchmark, allow_incomplete=True)
