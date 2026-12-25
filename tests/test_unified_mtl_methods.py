import copy

import cvxpy as cp
import numpy as np
import pytest
import torch

from libmoon.model.mtl_sampling import AuxiliaryBatchSampler
from libmoon.solver.gradient.methods.core.nash_mtl_core import NashMTLCore
from libmoon.solver.gradient.methods.core.sdmgrad_core import SDMGradCore


def assert_nested_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_nested_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for left, right in zip(a, b):
            assert_nested_equal(left, right)
    else:
        assert a == b


def test_nash_weighted_private_and_shared_clip():
    torch.manual_seed(0)
    shared = torch.nn.Linear(3, 4)
    heads = torch.nn.ModuleList([torch.nn.Linear(4, 1) for _ in range(2)])
    x = torch.randn(7, 3)
    losses = torch.stack([(h(shared(x)) - 1).square().mean() for h in heads])
    rows = [torch.autograd.grad(loss, list(shared.parameters()), retain_graph=True) for loss in losses]
    jac = torch.stack([torch.cat([v.flatten() for v in row]) for row in rows])
    weights = NashMTLCore(2).get_weights(jac)
    reference_loss = sum(losses[i] * weights[i] for i in range(2))
    reference = torch.autograd.grad(reference_loss, list(heads.parameters()), retain_graph=True)
    core = NashMTLCore(2)
    actual = core.backward(losses, list(shared.parameters()))
    torch.testing.assert_close(actual, weights, rtol=0, atol=0)
    for parameter, expected in zip(heads.parameters(), reference):
        torch.testing.assert_close(parameter.grad, expected, rtol=0, atol=0)
    norm = torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in shared.parameters()]))
    assert norm <= 1.000001
    assert core.last_diagnostics['solver_exception_count'] == 0


def test_nash_source_exception_policy_is_observable(monkeypatch):
    core = NashMTLCore(2, numerical_policy='author')
    def failed_solve(**kwargs):
        raise cp.error.SolverError('deliberate solver failure')
    monkeypatch.setattr(core.prob, 'solve', failed_solve)
    weights = core.get_weights(torch.eye(2))
    torch.testing.assert_close(weights, torch.ones(2), rtol=0, atol=0)
    assert core.last_diagnostics['solver_exceptions'] == ['SolverError']
    assert core.last_diagnostics['solver_exception_count'] == 1


@pytest.mark.parametrize('tasks', [2, 20])
def test_nash_state_restores_previous_iterate_and_update_schedule(tasks):
    generator = torch.Generator().manual_seed(0)
    j = torch.rand(tasks, 31, generator=generator) + .1
    core = NashMTLCore(tasks, update_weights_every=2)
    core.get_weights(j)
    restored = NashMTLCore(tasks, update_weights_every=2)
    restored.load_state_dict(copy.deepcopy(core.state_dict()))
    for scale in (1.1, .8):
        torch.testing.assert_close(core.get_weights(j * scale), restored.get_weights(j * scale), rtol=0, atol=0)
        assert_nested_equal(core.state_dict(), restored.state_dict())
    with pytest.raises(ValueError, match='configuration'):
        NashMTLCore(tasks).load_state_dict(core.state_dict())


def test_sdm_three_distinct_buffers_private_transport_and_resume():
    torch.manual_seed(1)
    shared = torch.nn.Linear(3, 4)
    heads = torch.nn.ModuleList([torch.nn.Linear(4, 1) for _ in range(2)])
    base = torch.randn(8, 3)
    values = []
    for index in range(3):
        features = shared(base + index * .01)
        values.append(torch.stack([(h(features) - 1).square().mean() for h in heads]))
    losses = torch.stack(values)
    private = torch.autograd.grad(losses.sum(), list(heads.parameters()), retain_graph=True)
    matrices = []
    for values in losses:
        rows = [torch.autograd.grad(v, list(shared.parameters()), retain_graph=True) for v in values]
        matrices.append(torch.stack([torch.cat([v.flatten() for v in row]) for row in rows]))
    expected = SDMGradCore(2, max_norm=0).get_gradient(matrices)
    core = SDMGradCore(2, max_norm=0)
    core.backward(losses, list(shared.parameters()))
    actual = torch.cat([p.grad.flatten() for p in shared.parameters()])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for parameter, gradient in zip(heads.parameters(), private):
        torch.testing.assert_close(parameter.grad, gradient, rtol=1e-6, atol=1e-6)
    restored = SDMGradCore(2, max_norm=0)
    restored.load_state_dict(copy.deepcopy(core.state_dict()))
    torch.testing.assert_close(core.get_gradient(matrices), restored.get_gradient(matrices), rtol=0, atol=0)


def test_sdm_does_not_silently_alias_or_clamp_invalid_cross_scale():
    base = torch.tensor([[1., 0., .2], [0., 2., .3]])
    matrices = [base, base * .8, base * 1.2 + .01]
    actual = SDMGradCore(2).get_gradient(matrices)
    aliased = SDMGradCore(2).get_gradient([matrices[-1]] * 3)
    assert not torch.allclose(actual, aliased)
    with pytest.raises(FloatingPointError, match='cross-diagonal'):
        SDMGradCore(2, gram_normalization='author_cross_diagonal').get_gradient([base, base, -base])
    corrected = SDMGradCore(2).get_gradient([base, base, -base])
    assert torch.isfinite(corrected).all()


def test_auxiliary_sampling_does_not_consume_primary_rng_and_restores():
    torch.manual_seed(2)
    before = torch.get_rng_state().clone()
    sampler = AuxiliaryBatchSampler(2)
    sample = sampler.choose(100, 10, 0)
    assert len(np.unique(sample)) == 10
    assert torch.equal(before, torch.get_rng_state())
    restored = AuxiliaryBatchSampler(2)
    restored.load_state_dict(sampler.state_dict())
    for stream in (0, 1):
        np.testing.assert_array_equal(sampler.choose(100, 10, stream), restored.choose(100, 10, stream))


@pytest.mark.parametrize('method', ['fairgrad', 'nashmtl', 'sdmgrad'])
def test_multimnist_new_routes_full_epoch_restore_and_paired_order(tmp_path, method):
    from libmoon.model.multimnist_training import MultiMNISTTrainer
    data = [dict(data=torch.full((1, 36, 36), float(i + 1)), labels_l=torch.tensor(i % 10),
                 labels_r=torch.tensor((i + 1) % 10)) for i in range(6)]
    trainer = MultiMNISTTrainer(method, 0, batch_size=4)
    trainer.train_epoch(data)
    trainer.save_checkpoint(tmp_path / 'epoch1.pt')
    first = trainer.train_epoch(data)
    trainer.save_checkpoint(tmp_path / 'epoch2.pt')
    restored = MultiMNISTTrainer(method, 0, batch_size=4)
    restored.load_checkpoint(tmp_path / 'epoch1.pt')
    second = restored.train_epoch(data)
    restored.save_checkpoint(tmp_path / 'resumed.pt')
    assert first['batch_order_sha256'] == second['batch_order_sha256']
    assert_nested_equal(torch.load(tmp_path / 'epoch2.pt', weights_only=True),
                        torch.load(tmp_path / 'resumed.pt', weights_only=True))
    assert restored.core.updates == restored.global_updates == 4
    if method == 'sdmgrad':
        assert first['auxiliary_order_sha256'] == second['auxiliary_order_sha256']
        assert first['total_sample_count'] == 18
