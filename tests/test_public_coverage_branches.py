"""Additional installed-user contracts for sampling, MOBO and MORL workflows."""
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.stats import norm


@pytest.fixture(autouse=True)
def restore_numpy_rng():
    state = np.random.get_state()
    yield
    np.random.set_state(state)


@pytest.mark.parametrize('correlation', [-.8, .6])
def test_lhsmu_applies_requested_gaussian_copula(correlation, monkeypatch):
    """For rows of normal samples, y0=z0 and y1=r*z0+sqrt(1-r²)*z1."""
    lhs = importlib.import_module('libmoon.solver.mobo.utils.lhs')
    target = np.array([[1., correlation], [correlation, 1.]])
    np.random.seed(2026)
    with monkeypatch.context() as patch:
        patch.setattr(lhs.linalg, 'cholesky', lambda matrix, lower: np.eye(2))
        independent = lhs.lhs(2, samples=12, criterion='lhsmu', correlation_matrix=target)
    np.random.seed(2026)
    actual = lhs.lhs(2, samples=12, criterion='lhsmu', correlation_matrix=target)
    z = norm.ppf(independent)
    expected = norm.cdf(np.column_stack((z[:, 0], correlation*z[:, 0]
                                         + np.sqrt(1-correlation**2)*z[:, 1])))
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
    assert (actual > 0).all() and (actual < 1).all()


def test_lhsmu_without_correlation_covers_each_stratum():
    from libmoon.solver.mobo.utils.lhs import lhs
    np.random.seed(404)
    result = lhs(3, samples=12, criterion='lhsmu')
    assert result.shape == (12, 3)
    for column in result.T:
        np.testing.assert_array_equal(np.sort((column * 12).astype(int)), np.arange(12))


@pytest.mark.parametrize(('field', 'value'), [
    ('schema_version', 2), ('purpose', 'final'), ('particles', True),
    ('front_samples', 1), ('preference_margin', 0), ('initialization_margin', .5),
    ('step_size', -1.), ('seeds', [-1]), ('seeds', [1, True]),
    ('methods', ['ls', 'ls']), ('methods', []),
    ('problems', []), ('problems', [dict(name='unknown', n_var=2, hv_ref=[2, 2])]),
    ('problems', [dict(name='ZDT1', n_var=1, hv_ref=[2, 2])]),
    ('problems', [dict(name='ZDT1', n_var=2, hv_ref=[1, 2])]),
    ('problems', [dict(name='ZDT1', n_var=2, hv_ref=[2, float('nan')])]),
    ('problems', [dict(name='ZDT1', n_var=2, hv_ref=[2, 2])]*2),
])
def test_benchmark_rejects_invalid_user_protocol_before_creating_output(tmp_path, field, value):
    from libmoon import benchmark
    config = benchmark.default_config()
    config[field] = value
    output = tmp_path / 'never-created'
    with pytest.raises(ValueError):
        benchmark.run_benchmark(config, output, device='cpu')
    assert not output.exists()


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_benchmark_extra_methods_produce_replayable_paired_outputs(tmp_path, device):
    from libmoon import benchmark
    config = benchmark.default_config()
    config.update(seeds=[9], particles=3, epochs=2, front_samples=21,
                  methods=['mgda', 'epo', 'pmgda', 'svgd'])
    config['problems'] = [dict(name='VLMOP2', n_var=2, hv_ref=[2., 2.])]
    output = tmp_path / 'development-benchmark'
    records = benchmark.run_benchmark(config, output, device=device)
    assert len(records) == 4 and all(item['status'] == 'completed' for item in records)
    assert benchmark.verify_benchmark(output) == dict(runs=4, failed_runs=0, replay='passed')
    settings = json.loads((output/'manifest.json').read_text())['solver_settings']
    assert settings['pmgda']['update_rule'] == 'pmgda_directional_backtracking.v2'
    assert settings['pmgda']['optimizer'] is None and settings['pmgda']['projection'] == 'problem_bounds'
    assert records[2]['update_rule'] == settings['pmgda']['update_rule']
    assert all(records[i]['update_rule'] == 'adam' for i in (0, 1, 3))
    paired = []
    for method, record in zip(config['methods'], records):
        with np.load(output / 'VLMOP2' / method / 'seed-9' / 'arrays.npz') as archive:
            assert np.isfinite(archive['trace_y']).all()
            paired.append((archive['initial_x'].copy(), archive['preferences'].copy()))
            if method == 'pmgda':
                sizes = np.diff(archive['trace_offsets'])
                assert (sizes == 1).any() and (sizes == config['particles']).sum() == config['epochs'] + 1
                assert record['objective_batches'] == len(sizes)
                assert record['point_evaluations'] == int(sizes.sum())
                assert record['attempted_point_evaluations'] == record['point_evaluations']
                assert len(archive['hv_trace']) == config['epochs'] + 1
    for initial, preferences in paired[1:]:
        np.testing.assert_array_equal(initial, paired[0][0])
        np.testing.assert_array_equal(preferences, paired[0][1])


def test_benchmark_retains_failed_variable_batch_prefix_and_runs_next_method(tmp_path, monkeypatch):
    from libmoon import benchmark
    config = benchmark.default_config()
    config.update(seeds=[9], particles=3, epochs=2, front_samples=21, methods=['pmgda', 'ls'])
    config['problems'] = [dict(name='VLMOP2', n_var=2, hv_ref=[2., 2.])]
    original = benchmark.make_solver
    def make_solver(method, problem, prefs, config):
        if method != 'pmgda':
            return original(method, problem, prefs, config)
        class FailingSolver:
            def solve(self, x):
                problem.evaluate(x)
                problem.evaluate(x[:1])
                def fail(_):
                    raise ArithmeticError('injected trial failure')
                problem.problem.evaluate = fail
                problem.evaluate(x[:1])
        return FailingSolver()
    monkeypatch.setattr(benchmark, 'make_solver', make_solver)
    output = tmp_path / 'failed-then-continued'
    records = benchmark.run_benchmark(config, output, device='cpu')
    assert [r['status'] for r in records] == ['failed', 'completed']
    failed = records[0]
    assert failed['objective_batches'] == 2 and failed['point_evaluations'] == 4
    assert failed['attempted_objective_batches'] == 3 and failed['attempted_point_evaluations'] == 5
    assert failed['final'] is None and failed['error']['type'] == 'ArithmeticError'
    with np.load(output/'VLMOP2/pmgda/seed-9/arrays.npz') as data:
        np.testing.assert_array_equal(data['trace_offsets'], [0, 3, 4])
    assert benchmark.verify_benchmark(output) == dict(runs=2, failed_runs=1, replay='passed')


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_qlognparego_real_same_device_resume_preserves_rng(tmp_path, device):
    pytest.importorskip('botorch.acquisition.multi_objective.parego')
    from libmoon.solver.mobo.unified_workflow import resume_mobo, run_mobo
    initial = np.array([[.1, .2], [.3, .7], [.6, .4], [.9, .8]])
    def values(x):
        return np.column_stack((np.square(x-.1).sum(axis=1), np.square(x-.9).sum(axis=1)))
    contract = dict(identity='qlognparego-device-regression', bounds=[[0., 0.], [1., 1.]],
                    n_obj=2, reference=[3., 3.])
    args = dict(**contract, method='qlognparego', seed=12, budget=6, batch=1,
                initial_design=initial, initial_observations=values(initial), initial_source='fixture',
                solver_options=dict(device=device, mc_samples=8, num_restarts=1, raw_samples=4, maxiter=4))
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state().clone() if device == 'cuda' else None
    calls = []
    def count(x):
        calls.extend(x.tolist())
        return values(x)
    whole = run_mobo(count, **args, output=tmp_path/'whole')
    calls.clear()
    prefix = run_mobo(count, **args, output=tmp_path/'prefix', stop_after=5)
    assert prefix['reused_initial'] == 4 and prefix['new_attempted'] == 1
    checkpoint = tmp_path/'prefix/checkpoint.json'
    before = checkpoint.read_bytes()
    final = resume_mobo(count, checkpoint, **contract, output=tmp_path/'resumed')
    assert len(calls) == 2 and final['completed'] == 6 and final['failed'] == 0
    assert checkpoint.read_bytes() == before
    assert torch.equal(cpu_rng, torch.get_rng_state())
    if cuda_rng is not None:
        assert torch.equal(cuda_rng, torch.cuda.get_rng_state())
    a = json.loads((tmp_path/'whole/checkpoint.json').read_text())['state']
    b = json.loads((tmp_path/'resumed/checkpoint.json').read_text())['state']
    for key in ('x', 'y', 'rng', 'acquisition_batches', 'hv', 'config'):
        assert a[key] == b[key], key
    assert whole['primary_hv'] == final['primary_hv']


def test_capql_probe_runs_real_updates_and_resumes_on_available_devices(tmp_path, monkeypatch):
    pytest.importorskip('mujoco')
    pytest.importorskip('morl_baselines')
    pytest.importorskip('mo_gymnasium')
    from libmoon.solver.morl import capql_baselines, capql_cli
    original = capql_baselines.make_pgmorl
    def short_environment(task):
        env = original(task)
        env._max_episode_steps = 25
        return env
    monkeypatch.setattr(capql_baselines, 'make_pgmorl', short_environment)
    args = SimpleNamespace(environment='MO-HalfCheetah-v2', seed=7, output=str(tmp_path/'probe'))
    capql_cli.probe(args)
    result = json.loads((tmp_path/'probe/probe-result.json').read_text())
    assert result['resume_continuation_exact']
    assert result['probe_environment_interactions'] == 1028
    expected_devices = {'cpu', 'cuda'} if torch.cuda.is_available() else {'cpu'}
    assert set(result['seconds_per_real_update']) == expected_devices
    assert all(value > 0 and np.isfinite(value) for value in result['seconds_per_real_update'].values())
    assert result['preferred_device'] in expected_devices
    assert (tmp_path/'probe/probe-checkpoint.pt').is_file()
