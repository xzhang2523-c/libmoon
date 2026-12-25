import csv
import json

import numpy as np
import pytest
import torch

from libmoon import benchmark


def small_config():
    config = benchmark.default_config()
    config.update(seeds=[4, 7], particles=3, epochs=2, front_samples=21, methods=['ls', 'tche'])
    config['problems'] = [dict(name='ZDT1', n_var=4, hv_ref=[1.1, 1.1])]
    return config


def test_independent_hv_and_igd_plus_oracles():
    points = np.array([[.2, .8], [.6, .3], [.7, .9], [.2, .8], [1.2, 0.]])
    assert benchmark.hv_2d(points, [1, 1]) == pytest.approx(.36)
    assert benchmark.hv_2d(np.empty((0, 2)), [1, 1]) == 0
    report = benchmark.metrics(np.array([[.5, .5]]), np.array([[0., 1.], [1., 0.]]), [1., 1.])
    assert report['hv'] == .25
    assert report['igd_plus'] == .5


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA is unavailable in this PyTorch environment'))])
def test_paired_runs_replay_and_evidence_tamper_detection(tmp_path, device):
    config = small_config()
    output = tmp_path / 'benchmark'
    records = benchmark.run_benchmark(config, output, device=device)
    assert len(records) == 4 and all(r['status'] == 'completed' for r in records)
    assert benchmark.verify_benchmark(output) == dict(runs=4, failed_runs=0, replay='passed')
    for seed in config['seeds']:
        with np.load(output / f'ZDT1/ls/seed-{seed}/arrays.npz') as a, np.load(output / f'ZDT1/tche/seed-{seed}/arrays.npz') as b:
            np.testing.assert_array_equal(a['initial_x'], b['initial_x'])
            np.testing.assert_array_equal(a['preferences'], b['preferences'])
            assert a['trace_x'].shape == (3, 3, 4)
    with pytest.raises(FileExistsError):
        benchmark.run_benchmark(config, output, device=device)
    path = output / 'ZDT1/ls/seed-4/arrays.npz'
    path.write_bytes(path.read_bytes() + b'tampered')
    with pytest.raises(AssertionError, match='Array hash'):
        benchmark.verify_benchmark(output)


def test_failure_is_saved_with_prefix_and_not_dropped_from_summary(tmp_path, monkeypatch):
    config = small_config()
    config.update(methods=['epo', 'ls'], seeds=[4])
    original = benchmark.make_solver

    def fail_epo(method, problem, prefs, config):
        if method != 'epo':
            return original(method, problem, prefs, config)

        class FailingSolver:
            def solve(self, x):
                problem.evaluate(x)
                raise RuntimeError('injected LP failure')
        return FailingSolver()

    monkeypatch.setattr(benchmark, 'make_solver', fail_epo)
    output = tmp_path / 'failed-sweep'
    records = benchmark.run_benchmark(config, output, device='cpu')
    assert [r['status'] for r in records] == ['failed', 'completed']
    assert records[0]['final'] is None and records[0]['objective_batches'] == 1
    assert (output / 'ZDT1/epo/seed-4/error.txt').is_file()
    assert benchmark.verify_benchmark(output)['failed_runs'] == 1
    with (output / 'summary.csv').open() as stream:
        failed = next(csv.DictReader(stream))
    assert failed['failed'] == '1' and failed['hv_mean'] == ''
    assert json.loads((output / 'manifest.json').read_text())['status'] == 'completed'


@pytest.mark.parametrize('key,value', [('epochs', 0), ('particles', 1), ('seeds', [1, 1]),
                                     ('dtype', 'float32'), ('methods', ['unknown']), ('step_size', float('nan'))])
def test_invalid_protocol_is_rejected_before_outputs(tmp_path, key, value):
    config = small_config()
    config[key] = value
    output = tmp_path / 'invalid'
    with pytest.raises(ValueError):
        benchmark.run_benchmark(config, output, 'cpu')
    assert not output.exists()
