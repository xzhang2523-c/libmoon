"""Fixed-tensor and interface checks; no model forward, GP fit or oracle call."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from libmoon.solver.mobo import qlogehvi_workflow as qlog
from libmoon.solver.mobo.unified_workflow import resume_mobo, run_mobo
from libmoon.solver.psl.hv1_workflow import HV1PSLWorkflow, hv1_loss, sample_angular_directions

_select_with_mock_backend = qlog._select_qlogehvi


@pytest.fixture(autouse=True)
def forbid_model_calls(monkeypatch):
    def no_forward(*args, **kwargs):
        pytest.fail('A model/module forward is outside this verification scope')
    monkeypatch.setattr(torch.nn.Module, '_call_impl', no_forward)
    monkeypatch.setattr(qlog, '_select_qlogehvi', no_forward)


@pytest.mark.parametrize('y,p,r,variant,expected,gradient', [
    ([.5, 0.], [.5, .5], [1., 1.], 'author', -1., [4., 0.]),
    ([2., 0.], [.5, .5], [1., 1.], 'author', 2., [2., 0.]),
    ([1., 0.], [.5, .5], [1., 1.], 'author', 0., [2., 0.]),
    ([1., 0.], [.5, .5], [1., 1.], 'paper', 0., [0., 0.]),
    ([2., 0., 0.], [.5, .5, .5], [1., 1., 1.], 'paper', 2., [2., 0., 0.]),
    ([2., 0., 0.], [.5, .5, .5], [1., 1., 1.], 'author', 8., [24., 0., 0.]),
])
def test_hv1_radial_branches_against_fixed_analytic_values(y, p, r, variant, expected, gradient):
    objectives = torch.tensor([y], dtype=torch.float64, requires_grad=True)
    loss = hv1_loss(objectives, [p], r, variant=variant)
    actual = torch.autograd.grad(loss, objectives)[0]
    assert loss.item() == pytest.approx(expected)
    torch.testing.assert_close(actual, torch.tensor([gradient], dtype=torch.float64))


def test_hv1_rejects_invalid_inputs_and_preserves_first_argmin_gradient():
    y = torch.tensor([[.5, .5]], dtype=torch.float64, requires_grad=True)
    loss = hv1_loss(y, [[.5, .5]], [1., 1.])
    torch.testing.assert_close(torch.autograd.grad(loss, y)[0], torch.tensor([[4., 0.]], dtype=y.dtype))
    for direction in ([[0., 1.]], [[float('nan'), 1.]], [[1., 1., 1.]]):
        with pytest.raises(ValueError):
            hv1_loss(y, direction, [1., 1.])
    with pytest.raises(ValueError, match='variant'):
        hv1_loss(y, [[.5, .5]], [1., 1.], variant='unknown')


@pytest.mark.parametrize('n_obj', [2, 3])
def test_angular_sampler_matches_source_mapping_and_checkpointed_stream(n_obj, tmp_path):
    seed, batch = 13, 6
    theta = np.random.RandomState(seed).uniform(0, np.pi / 2, size=(batch, n_obj - 1))
    if n_obj == 2:
        expected = np.column_stack([np.sin(theta[:, 0]), np.cos(theta[:, 0])])
    else:
        a, b = theta[:, 0], theta[:, 1]
        expected = np.column_stack([np.sin(a) * np.sin(b), np.sin(a) * np.cos(b), np.cos(a)])
    actual = sample_angular_directions(np.random.RandomState(seed), batch, n_obj)
    np.testing.assert_array_equal(actual.numpy(), np.clip(expected, .01, .99).astype(np.float32))
    assert not np.allclose(actual.numpy().sum(axis=1), 1.)

    class Problem:
        n_var = 2
        lbound = np.array([-1., -1.])
        ubound = np.array([1., 1.])
        def evaluate(self, x):
            pytest.fail('No objective evaluation is authorized')
    problem = Problem()
    problem.n_obj = n_obj
    original_rng = torch.get_rng_state().clone()
    first = HV1PSLWorkflow(problem, identity='fixed-fixture', reference=[1.] * n_obj,
                           seed=seed, batch_size=batch)
    first.sample_directions()
    first.save(tmp_path / 'hv1.pt')
    second = HV1PSLWorkflow(problem, identity='fixed-fixture', reference=[1.] * n_obj,
                            seed=seed, batch_size=batch)
    second.load(tmp_path / 'hv1.pt')
    torch.testing.assert_close(first.sample_directions(), second.sample_directions(), rtol=0, atol=0)
    assert first.completed == second.completed == 0
    assert torch.equal(original_rng, torch.get_rng_state())
    wrong = HV1PSLWorkflow(problem, identity='fixed-fixture', reference=[2.] * n_obj,
                           seed=seed, batch_size=batch)
    with pytest.raises(ValueError, match='contract'):
        wrong.load(tmp_path / 'hv1.pt')
    with pytest.raises(ValueError, match='directions'):
        second.generate([[0.] * n_obj])


def test_qlogehvi_fixed_values_and_backend_constructor_contract():
    y, reference = qlog._maximization_data([[1., 2.], [3., 4.]], [5., 6.])
    torch.testing.assert_close(y, torch.tensor([[-1., -2.], [-3., -4.]], dtype=torch.float64))
    torch.testing.assert_close(reference, torch.tensor([-5., -6.], dtype=torch.float64))
    seen = {}
    def partition(**kwargs):
        seen['partition'] = kwargs
        return 'partition'
    def sampler(**kwargs):
        seen['sampler'] = kwargs
        return 'sampler'
    def acquisition(**kwargs):
        seen['acquisition'] = kwargs
        return 'acquisition'
    backend = SimpleNamespace(partition=partition, sampler=sampler, acquisition=acquisition)
    model = object()
    result = qlog._build_acquisition(backend, model, y, reference, mc_samples=32, sampler_seed=9)
    assert result == 'acquisition'
    assert seen['partition']['Y'] is y and seen['partition']['ref_point'] is reference
    assert seen['sampler'] == dict(sample_shape=torch.Size([32]), seed=9)
    assert seen['acquisition'] == dict(model=model, ref_point=[-5., -6.],
                                       partitioning='partition', sampler='sampler')
    with pytest.raises(ValueError, match='observations'):
        qlog._maximization_data([[1., float('nan')]], [3., 3.])


def test_installed_botorch_exposes_the_required_backend_without_model_creation():
    backend = qlog._load_backend()
    assert backend.acquisition.__name__ == 'qLogExpectedHypervolumeImprovement'
    assert backend.gp.__name__ == 'SingleTaskGP'
    assert callable(backend.fit) and callable(backend.optimize)


def test_qlogehvi_candidate_wiring_with_inert_backend(monkeypatch):
    # Each backend object is an inert Python fixture. No GP, acquisition
    # forward, fit, optimizer, or objective function is evaluated here.
    seen = {}
    def gp(x, y, **kwargs):
        seen['x'], seen['y'], seen['transform'] = x, y, kwargs['outcome_transform']
        return SimpleNamespace(likelihood='likelihood', parameters=lambda: [])
    def fit(mll):
        seen['fit_fixture'] = mll
    def optimize(**kwargs):
        seen['optimize'] = kwargs
        return torch.tensor([[.2, .7], [.8, .3]], dtype=torch.float64), torch.tensor(0.)
    def partition(**kwargs):
        seen['partition'] = kwargs
        return 'partition'
    def acquisition(**kwargs):
        seen['acquisition'] = kwargs
        return 'acquisition'
    backend = SimpleNamespace(gp=gp, fit=fit, optimize=optimize, partition=partition,
        acquisition=acquisition, mll=lambda likelihood, model: (likelihood, model),
        standardize=lambda m: SimpleNamespace(to=lambda device: ('standardize', m)),
        sampler=lambda **kw: ('sampler', kw))
    monkeypatch.setattr(qlog, '_load_backend', lambda: backend)
    options = dict(mc_samples=16, num_restarts=2, raw_samples=4, maxiter=7)
    unit, _, _ = _select_with_mock_backend([[.1, .2], [.4, .9]], [[1., 2.], [3., 4.]],
                                          [5., 6.], 2, options)
    np.testing.assert_array_equal(unit, [[.2, .7], [.8, .3]])
    torch.testing.assert_close(seen['y'], torch.tensor([[-1., -2.], [-3., -4.]], dtype=torch.float64))
    torch.testing.assert_close(seen['partition']['ref_point'], torch.tensor([-5., -6.], dtype=torch.float64))
    assert seen['transform'] == ('standardize', 2)
    assert seen['optimize']['q'] == 2 and seen['optimize']['sequential'] is False
    assert seen['optimize']['options'] == {'maxiter': 7}
    assert seen['optimize']['num_restarts'] == 2 and seen['optimize']['raw_samples'] == 4


@pytest.mark.parametrize('method', ['sobol', 'qlogehvi'])
def test_unified_initial_observation_reuse_and_resume_without_query(method, tmp_path):
    def forbidden(_):
        pytest.fail('An oracle query is outside this verification scope')
    design = [[.1, .2], [.3, .7], [.6, .4], [.9, .8]]
    saved = [[.7, 1.3], [.5, 1.5], [.3, 1.8], [.8, 1.1]]
    contract = dict(identity='fixed-observations', bounds=[[-2., -1.], [2., 3.]],
                    n_obj=2, reference=[3., 3.])
    torch_before = torch.get_rng_state().clone()
    prefix = run_mobo(forbidden, **contract, method=method, seed=5, budget=8, batch=2,
        initial_design=design, initial_observations=saved, initial_source='fixed-array-fixture',
        output=tmp_path / 'prefix', stop_after=4)
    assert prefix['completed'] == prefix['charged'] == prefix['reused_initial'] == 4
    assert prefix['new_attempted'] == prefix['failed'] == 0
    original = (tmp_path / 'prefix/checkpoint.json').read_bytes()
    result = resume_mobo(forbidden, tmp_path / 'prefix/checkpoint.json', **contract,
                         output=tmp_path / 'copy', stop_after=4)
    assert result['completed'] == result['reused_initial'] == 4
    assert result['new_attempted'] == 0
    assert (tmp_path / 'prefix/checkpoint.json').read_bytes() == original
    assert torch.equal(torch_before, torch.get_rng_state())
    state = json.loads((tmp_path / 'copy/checkpoint.json').read_text(encoding='utf-8'))['state']
    np.testing.assert_array_equal(state['y'], saved)
    expected_x = np.asarray(contract['bounds'][0]) + np.asarray(design) * (
        np.asarray(contract['bounds'][1]) - np.asarray(contract['bounds'][0]))
    np.testing.assert_array_equal(state['x'], expected_x)


def test_qlogehvi_refuses_changed_contract_and_journal_without_query(tmp_path):
    def forbidden(_):
        pytest.fail('An oracle query is outside this verification scope')
    design = [[.1, .2], [.3, .7]]
    contract = dict(identity='fixed', bounds=[[0., 0.], [1., 1.]], n_obj=2, reference=[3., 3.])
    run_mobo(forbidden, **contract, method='qlogehvi', seed=1, budget=4, batch=1,
        initial_design=design, initial_observations=[[.2, .8], [.3, .7]],
        initial_source='fixed-values', output=tmp_path / 'prefix', stop_after=2)
    cp = tmp_path / 'prefix/checkpoint.json'
    with pytest.raises(ValueError, match='contract'):
        resume_mobo(forbidden, cp, **dict(contract, reference=[4., 4.]),
                    output=tmp_path / 'bad-reference', stop_after=2)
    assert not (tmp_path / 'bad-reference').exists()
    with (tmp_path / 'prefix/queries.jsonl').open('a', encoding='utf-8') as f:
        f.write('{"event":"attempt"}\n')
    with pytest.raises(ValueError, match='Journal'):
        resume_mobo(forbidden, cp, **contract, output=tmp_path / 'bad-journal', stop_after=2)
    assert not (tmp_path / 'bad-journal').exists()


def test_explicit_qlogehvi_bridge_keeps_observations_and_requires_source_receipt(tmp_path):
    def forbidden(_):
        pytest.fail('A checkpoint bridge must not query an objective')
    contract = dict(identity='bridge-fixture', bounds=[[0., 0.], [1., 1.]],
                    n_obj=2, reference=[3., 3.])
    qlog.run_qlogehvi(forbidden, **contract, seed=4, budget=4, batch=2,
        initial_design=[[.2, .3], [.7, .8]], initial_observations=[[.4, .6], [.6, .4]],
        initial_source='already-observed', output=tmp_path / 'source', stop_after=2)
    cp = tmp_path / 'source/checkpoint.json'
    original = cp.read_bytes()
    state, journal, digest = qlog._read_checkpoint(cp)
    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError, match='source identity'):
        qlog.bridge_qlogehvi_checkpoint(cp, output=tmp_path / 'rejected', device='cpu',
            expected_source_runtime=state['runtime'], expected_source_digest='wrong')
    assert not (tmp_path / 'rejected').exists()
    transition = qlog.bridge_qlogehvi_checkpoint(cp, output=tmp_path / 'bridge', device='cpu',
        expected_source_runtime=state['runtime'], expected_source_digest=digest, init_batch_limit=8)
    copied, copied_journal, _ = qlog._read_checkpoint(tmp_path / 'bridge/checkpoint.json')
    assert copied['x'] == state['x'] and copied['y'] == state['y']
    assert copied['rng'] == state['rng'] and copied_journal == journal
    assert copied['completed'] == 2 and transition['new_oracle_queries'] == 0
    assert transition['future_cross_device_trajectory_equivalence'] is False
    qlog.resume_qlogehvi(forbidden, tmp_path / 'bridge/checkpoint.json', **contract,
        output=tmp_path / 'resume', stop_after=2)
    assert cp.read_bytes() == original and torch.equal(rng, torch.get_rng_state())
