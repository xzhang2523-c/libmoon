import pytest
import torch

from libmoon.solver.offline import PCD, ParetoFlow
from libmoon.solver.offline.pcd import _reweight


@pytest.mark.parametrize("method", [PCD, ParetoFlow])
@pytest.mark.parametrize("m", [2, 3])
def test_fixed_data_repeatable_and_bounded(method, m):
    x = torch.linspace(-2, 2, 32, dtype=torch.double)[:, None]
    y = (x - torch.arange(m)).square()
    x = torch.cat([x, torch.ones_like(x)], 1)
    before = torch.random.get_rng_state()
    model = method(hidden=16, seed=2)
    with pytest.raises(RuntimeError, match="fit"):
        model.sample(3)
    model.fit(x, y, steps=10, batch_size=12)
    designs = model.sample(6, seed=5, steps=6)
    assert torch.equal(before, torch.random.get_rng_state())
    assert designs.shape == (6, 2) and torch.isfinite(designs).all()
    assert (designs >= x.amin(0)).all() and (designs <= x.amax(0)).all()
    torch.testing.assert_close(model.sample(6, seed=5, steps=6), designs)
    assert len(model.losses) == 10
    with pytest.raises(ValueError):
        model.sample(0)
    with pytest.raises(ValueError):
        model.fit(x, y[:-1], steps=1)


def test_pcd_dominance_weight_and_given_targets():
    y = torch.tensor([[0., 1.], [1., 0.], [1., 1.], [1., 1.]])
    weights = _reweight(y, bins=4, k=1., tau=1.)
    assert weights.mean() == pytest.approx(1.)
    assert weights[0] == weights[1] > weights[2] == weights[3]
    assert (weights[2] / weights[0]).item() == pytest.approx(4 / 3 * torch.exp(torch.tensor(-2.)).item())
    model = PCD(hidden=8).fit(y, y, steps=2)
    result = model.sample(2, targets=y[:2], steps=4)
    assert result.shape == (2, 2)
    with pytest.raises(ValueError, match="target"):
        model.sample(2, targets=y, steps=4)
