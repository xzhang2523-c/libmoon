"""Real backend and recovery tests for the sequential ParEGO adapter."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip('botorch.acquisition.multi_objective.parego')
from libmoon.solver.mobo import qlognparego_workflow as parego
from libmoon.solver.mobo.unified_workflow import resume_mobo, run_mobo


DESIGN = np.array([[.1, .2], [.3, .7], [.6, .4], [.9, .8]])
OPTIONS = dict(mc_samples=8, num_restarts=1, raw_samples=4, maxiter=4)
CONTRACT = dict(identity='parego-recovery-test', bounds=[[-2., -1.], [2., 3.]],
                n_obj=2, reference=[30., 30.])


def values(x):
    return np.column_stack((np.sum(x*x, axis=1), np.sum((x-.5)**2, axis=1)))


@pytest.fixture(autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_real_acquisition_matches_upstream_minimization_and_pending():
    backend = parego._load_backend()
    x = torch.tensor(DESIGN, dtype=torch.float64)
    y, ref = parego._maximization_data(values(DESIGN), [30., 30.])
    torch.testing.assert_close(y, -torch.tensor(values(DESIGN)), rtol=0, atol=0)
    torch.testing.assert_close(ref, torch.tensor([-30., -30.], dtype=torch.float64))
    model = backend.gp(x, y, outcome_transform=backend.standardize(m=2))
    weights = torch.tensor([.25, .75], dtype=x.dtype)
    pending = x[:1]
    wrapped = parego._build_acquisition(backend, model, x, weights, pending,
                                       mc_samples=16, sampler_seed=42)
    direct = backend.acquisition(model=model, X_baseline=x, scalarization_weights=weights,
        X_pending=pending, sampler=backend.sampler(sample_shape=torch.Size([16]), seed=42),
        prune_baseline=False, cache_root=True)
    a = torch.tensor([[[.4, .8]], [[.8, .4]]], dtype=x.dtype, requires_grad=True)
    b = a.detach().clone().requires_grad_(True)
    torch.testing.assert_close(wrapped(a), direct(b), rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(wrapped(a).sum(), a)[0],
                               torch.autograd.grad(direct(b).sum(), b)[0], rtol=0, atol=0)


def test_sequential_candidates_have_fresh_weights_and_correct_pending(monkeypatch):
    real = parego._load_backend()
    seen = []
    def optimize(**kwargs):
        acq = kwargs['acq_function']
        seen.append((acq.scalarization_weights.clone(),
                     None if acq.X_pending is None else acq.X_pending.clone()))
        point = torch.tensor([[.2 + .1*len(seen), .7]], dtype=torch.float64)
        assert kwargs['q'] == 1 and kwargs['retry_on_optimization_warning'] is False
        return point, torch.tensor(0.)
    backend = SimpleNamespace(**vars(real))
    backend.optimize = optimize
    backend.fit = lambda _: None
    monkeypatch.setattr(parego, '_load_backend', lambda: backend)
    with parego._randomness(torch.device('cpu')):
        torch.random.default_generator.manual_seed(5)
        points, _, _, trace = parego._select_qlognparego(DESIGN, values(DESIGN),
            [30., 30.], 3, dict(OPTIONS, device='cpu'))
    assert seen[0][1] is None
    for index in (1, 2):
        np.testing.assert_array_equal(seen[index][1].numpy(), points[:index])
    assert not torch.equal(seen[0][0], seen[1][0])
    assert all(torch.all(w >= 0) and abs(w.sum().item()-1) < 1e-14 for w, _ in seen)
    assert [row['pending_count'] for row in trace['candidates']] == [0, 1, 2]


def test_real_query_batch_resume_exact_and_no_initial_requery(tmp_path):
    physical = np.array(CONTRACT['bounds'][0]) + DESIGN * (
        np.array(CONTRACT['bounds'][1]) - np.array(CONTRACT['bounds'][0]))
    args = dict(**CONTRACT, method='qlognparego', seed=9, budget=8, batch=2,
                initial_design=DESIGN, initial_observations=values(physical),
                initial_source='saved-unit-test-values', solver_options=OPTIONS)
    before = torch.get_rng_state().clone()
    whole = run_mobo(values, **args, output=tmp_path/'whole')
    calls = []
    def count(x):
        calls.extend(x.tolist())
        return values(x)
    prefix = run_mobo(count, **args, output=tmp_path/'prefix', stop_after=6)
    assert len(calls) == prefix['new_attempted'] == 2
    assert prefix['reused_initial'] == 4
    original = (tmp_path/'prefix/checkpoint.json').read_bytes()
    final = resume_mobo(count, tmp_path/'prefix/checkpoint.json', **CONTRACT,
                        output=tmp_path/'resumed')
    assert len(calls) == 4 and final['completed'] == 8 and final['failed'] == 0
    assert (tmp_path/'prefix/checkpoint.json').read_bytes() == original
    assert torch.equal(before, torch.get_rng_state())
    a = json.loads((tmp_path/'whole/checkpoint.json').read_text())['state']
    b = json.loads((tmp_path/'resumed/checkpoint.json').read_text())['state']
    for key in ('x', 'y', 'rng', 'acquisition_batches', 'hv', 'config'):
        assert a[key] == b[key], key
    assert whole['primary_hv'] == final['primary_hv']
    with pytest.raises(ValueError, match='contract'):
        resume_mobo(count, tmp_path/'resumed/checkpoint.json',
            **dict(CONTRACT, reference=[31., 31.]), output=tmp_path/'bad')
    assert len(calls) == 4
    resume_mobo(lambda _: pytest.fail('Completed result queried again'),
        tmp_path/'resumed/checkpoint.json', **CONTRACT, output=tmp_path/'copy')


def test_oracle_failure_cannot_be_silently_replayed(tmp_path, monkeypatch):
    monkeypatch.setattr(parego, '_select_qlognparego',
        lambda *args: (np.array([[.4, .5]]), 0., 0., {}))
    def fail(_):
        raise RuntimeError('recorded oracle failure')
    with pytest.raises(RuntimeError, match='recorded oracle'):
        run_mobo(fail, **CONTRACT, method='qlognparego', seed=1, budget=5, batch=1,
            initial_design=DESIGN, initial_observations=values(DESIGN),
            initial_source='test', output=tmp_path/'failed')
    failure = json.loads((tmp_path/'failed/failure.json').read_text())
    assert failure['phase'] == 'oracle' and failure['attempted'] == 5
    with pytest.raises(ValueError, match='Journal'):
        resume_mobo(fail, tmp_path/'failed/checkpoint.json', **CONTRACT,
                    output=tmp_path/'retry')
    assert not (tmp_path/'retry').exists()


@pytest.mark.parametrize('options', [{'device': 'mps'}, {'device': 'cpu:0'},
    {'mc_samples': True}, {'maxiter': 0}, {'raw_samples': 1, 'num_restarts': 2}])
def test_bad_options_do_not_create_output_or_query(tmp_path, options):
    with pytest.raises(ValueError):
        run_mobo(lambda _: pytest.fail('invalid config queried'), **CONTRACT,
            method='qlognparego', seed=0, budget=8, batch=2, initial_design=DESIGN,
            output=tmp_path/'invalid', solver_options=options)
    assert not (tmp_path/'invalid').exists()
