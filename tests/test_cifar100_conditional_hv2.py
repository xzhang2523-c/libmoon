import copy

import pytest
import torch
from torch.nn import functional as F

from libmoon.model.cifar100 import CIFAR100MultiHead
from libmoon.model.cifar100_conditional_hv2 import CIFAR100ConditionalHV2, conditional_hv2_update
from libmoon.model.cifar100_grouped_moo import ANIMALS_PEOPLE, PLANTS_OBJECTS_SCENES


@pytest.fixture
def batch():
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(17)
    x = torch.randn((20, 3, 32, 32), generator=rng)
    tasks = torch.arange(20, dtype=torch.long)
    targets = torch.arange(20, dtype=torch.long).remainder(5)
    directions = torch.tensor([[.01, .99], [.35, .94]])
    return x, tasks, targets, directions


def model():
    torch.manual_seed(13)
    return CIFAR100ConditionalHV2(architecture='cifar100_coarse20_gn16_32_64.v1')


def test_zero_conditioner_preserves_task_routing(batch):
    x, tasks, _, directions = batch
    net = model().eval()
    with torch.no_grad():
        inherited = CIFAR100MultiHead.forward(net, x, tasks)
        for direction in directions:
            torch.testing.assert_close(net(x, tasks, direction), inherited, rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError, match='positive'):
        net(x, tasks, torch.tensor([0., 1.]))


def independent_loss(net, x, tasks, targets, directions):
    rows = []
    for d in directions:
        logits = net(x, tasks, d)
        losses = torch.stack([F.cross_entropy(logits[tasks == i], targets[tasks == i]) for i in range(20)])
        group0 = losses[list(ANIMALS_PEOPLE)].mean()
        group1 = losses[list(PLANTS_OBJECTS_SCENES)].mean()
        rows.append(torch.maximum((group0 / d[0]).square(), (group1 / d[1]).square()))
    return torch.stack(rows).mean()


def test_author_clipping_matches_independent_actual_update(batch):
    x, tasks, targets, directions = batch
    actual = model()
    reference = copy.deepcopy(actual)
    opt = torch.optim.SGD(actual.parameters(), lr=.002)
    ref_opt = torch.optim.SGD(reference.parameters(), lr=.002)
    reference.train()
    ref_opt.zero_grad(set_to_none=True)
    expected_loss = independent_loss(reference, x, tasks, targets, directions)
    expected_loss.backward()
    grads = [p.grad for p in reference.parameters() if p.grad is not None]
    expected_norm = torch.linalg.vector_norm(torch.stack([g.norm(2) for g in grads]), 2)
    assert float(expected_norm) > 4.
    factor = min(1., 4. / (float(expected_norm) + 1e-6))
    for grad in grads:
        grad.mul_(factor)
    ref_opt.step()
    result = conditional_hv2_update(actual, opt, x, tasks, targets, directions)
    assert result['clip_norm'] == 4.
    assert result['loss'] == pytest.approx(float(expected_loss), rel=1e-6)
    assert result['gradient_norm_before_clip'] == pytest.approx(float(expected_norm), rel=1e-6)
    for left, right in zip(actual.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize('clip_norm', [None, 4.0])
def test_recovery_and_input_contract(batch, tmp_path, clip_norm):
    x, tasks, targets, directions = batch
    net = model(); opt = torch.optim.Adam(net.parameters(), lr=.001)
    first = conditional_hv2_update(net, opt, x, tasks, targets, directions, clip_norm=clip_norm)
    assert first['clip_norm'] == clip_norm and first['gradient_norm_before_clip'] > 4.
    path = tmp_path / 'state.pt'
    torch.save({'model': net.state_dict(), 'optimizer': opt.state_dict(), 'clip_norm': clip_norm}, path)
    expected = conditional_hv2_update(net, opt, x, tasks, targets, directions, clip_norm=clip_norm)
    restored = model(); restored_opt = torch.optim.Adam(restored.parameters(), lr=.001)
    saved = torch.load(path, map_location='cpu', weights_only=True)
    restored.load_state_dict(saved['model']); restored_opt.load_state_dict(saved['optimizer'])
    actual = conditional_hv2_update(restored, restored_opt, x, tasks, targets, directions,
                                    clip_norm=saved['clip_norm'])
    assert actual == expected
    for left, right in zip(net.parameters(), restored.parameters(), strict=True):
        assert torch.equal(left, right)
    with pytest.raises(ValueError, match='twenty tasks'):
        conditional_hv2_update(restored, restored_opt, x[:-1], tasks[:-1], targets[:-1], directions)
    with pytest.raises(ValueError, match='clip_norm'):
        conditional_hv2_update(restored, restored_opt, x, tasks, targets, directions, clip_norm=0.)


def test_unordered_task_rows_preserve_the_grouped_objective(batch):
    x, tasks, targets, directions = batch
    order = torch.tensor([7, 3, 14, 0, 19, 1, 4, 8, 2, 18, 5, 6, 11, 15, 9, 12, 13, 10, 16, 17])
    x, tasks, targets = x[order], tasks[order], targets[order]
    net = model(); reference = copy.deepcopy(net)
    expected = independent_loss(reference, x, tasks, targets, directions)
    actual = conditional_hv2_update(net, torch.optim.SGD(net.parameters(), lr=.001),
                                    x, tasks, targets, directions)
    assert actual['loss'] == pytest.approx(float(expected), rel=1e-6)
