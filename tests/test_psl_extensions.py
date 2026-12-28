import pytest
import torch
from torch import nn

from libmoon.solver.psl import (
    MOSEL, NeuralES, PaLoRA, palora_preferences, phn_hvvs_loss, voronoi_preferences,
)


@pytest.mark.parametrize("layer,shape", [(nn.Linear(2, 3), (5, 2)), (nn.Conv2d(2, 4, 3), (5, 2, 6, 6))])
def test_palora_endpoint_interpolation_and_base_weights(layer, shape):
    model = PaLoRA(layer, 2, rank=2, alpha=1.5)
    x = torch.ones(shape)
    base = layer.weight.detach().clone()
    torch.testing.assert_close(model(x, [0., 1.]), layer(x))
    with torch.no_grad():
        model.adapters[0].left[0].fill_(1)
        model.adapters[0].right.fill_(0.25)
    a, b = model(x, [1., 0.]), model(x, [0., 1.])
    assert not torch.equal(a, b)
    torch.testing.assert_close(model(x, [.3, .7]), .3 * a + .7 * b)
    torch.testing.assert_close(base, layer.weight)
    model(x, [.3, .7]).sum().backward()
    assert layer.weight.grad is not None and model.adapters[0].left.grad.norm() > 0
    with pytest.raises(ValueError):
        model(x, [.4, .4])


def test_palora_annealing_and_training():
    initial = palora_preferences(3, 2, 0.)
    torch.testing.assert_close(initial, torch.full((6, 3), 1 / 3))
    final = palora_preferences(3, 2, 1., epsilon=0)
    torch.testing.assert_close(final.sum(1), torch.ones(6))
    assert final.amax() == 1
    model = PaLoRA(nn.Linear(2, 3), 3)
    x = torch.ones(5, 2)
    loss = model.training_loss(x, 0., lambda a, b: (a - b).square().mean(0), final)
    torch.testing.assert_close(loss, 2 * model.model(x).square().mean(0).sum())


def test_phn_hvvs_volume_and_alignment():
    y = torch.tensor([[.2, .7], [.6, .3], [.7, .8]], dtype=torch.double, requires_grad=True)
    r = torch.tensor([[.25, .75], [.65, .35], [.45, .55]], dtype=y.dtype)
    hv = phn_hvvs_loss(y, r, [1, 1], penalty=0.)
    assert -hv.item() == pytest.approx(.4 * .3 + .4 * .7)
    grad, = torch.autograd.grad(hv, y)
    torch.testing.assert_close(grad, y.new_tensor([[.3, .4], [.4, .4], [0., 0.]]))
    torch.testing.assert_close(phn_hvvs_loss(y, r, [1, 1]), hv)
    assert phn_hvvs_loss(y, r.flip(0), [1, 1]) > hv
    assert torch.autograd.gradcheck(lambda z: phn_hvvs_loss(z, r, [1, 1], penalty=0), (y,))
    z = torch.tensor([[.2, .3, .5]])
    assert -phn_hvvs_loss(z, z, [1., 1., 1.]).item() == pytest.approx(.8 * .7 * .5)


@pytest.mark.parametrize("m", [2, 3])
def test_preference_cells(m):
    args = dict(count=6, n_obj=m, seed=32, probes=128, generations=3)
    before = torch.random.get_rng_state()
    r = voronoi_preferences(**args)
    assert torch.equal(before, torch.random.get_rng_state())
    torch.testing.assert_close(r, voronoi_preferences(**args))
    torch.testing.assert_close(r.sum(1), torch.ones(6))
    assert r.min() >= 0 and r.unique(dim=0).shape == (6, m)
    if m == 2:
        assert torch.equal((6 * r[:, 0]).floor(), torch.arange(6))


def test_neural_es_black_box_budget_and_rank_invariance():
    model = NeuralES(2, 4, block_size=2, lower=-1, upper=1)
    r = voronoi_preferences(3, 2)
    calls = []

    def evaluate(x):
        assert not torch.is_grad_enabled() and not x.requires_grad
        assert x.abs().max() <= 1
        calls.append(len(x))
        return torch.stack(((x + 1).square().sum(1), (x - 1).square().sum(1)), dim=1)

    a = model.evolution_loss(r, evaluate, population=6, generator=torch.Generator().manual_seed(1))
    b = model.evolution_loss(r, lambda x: 2 * evaluate(x), population=6,
                             generator=torch.Generator().manual_seed(1))
    assert calls == [18, 18]
    torch.testing.assert_close(a, b)
    a.backward()
    assert torch.isfinite(model.head.weight.grad).all()
    assert model.head.weight.grad.norm() > 0
    assert model(r).shape == (3, 4)
    with pytest.raises(ValueError):
        NeuralES(2, 5, block_size=3)


def test_mosel_single_pass_and_rates():
    class Head(nn.Linear):
        def forward(self, features, r):
            return super().forward(features) * r

    model = MOSEL(nn.Linear(3, 4), Head(4, 2), 2)
    groups = model.parameter_groups()
    assert groups[0]["lr"] > groups[1]["lr"]
    counter = []
    model.representation.register_forward_hook(lambda *args: counter.append(1))
    batch = torch.ones(8, 3)
    loss = model.training_loss(batch, 1., lambda a, b: (a - b).square().mean(0))
    loss.backward()
    assert counter == [1]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    with pytest.raises(ValueError):
        model.parameter_groups(lr=1e-4, alignment_lr=1e-3)
