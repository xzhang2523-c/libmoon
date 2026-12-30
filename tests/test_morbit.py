"""Analytic checks for the single-loop MORBiT updates (Gu et al., ICLR 2023)."""

import pytest
import torch

from examples.morbit import lower, response, upper
from libmoon.solver.bilevel import MORBiTSolver


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


def test_old_dual_new_response_and_nonidentity_hessian():
    def g(x, y):
        return (y[0] - 2 * x[0]).square() + 2 * (y[1] + x[0]).square()

    def f(x, y):
        return torch.stack((y[0] + x[0], 3 * y[1] - 2 * x[0]))

    # One lower step gives (.5, -.5). At the old x the losses are 1.5 and -3.5.
    # Implicit gradients are 3 and -5, averaged with the incoming uniform weights.
    x, y = tensor([1.]), tensor([0., 0.])
    solver = MORBiTSolver(g, f, n_epoch=1, step_size=0.1, inner_lr=0.125,
                          dual_lr=0.05, linear_steps=2)
    with torch.no_grad():
        out = solver.solve(x, y)
    torch.testing.assert_close(out["y"], tensor([0.5, -0.5]))
    torch.testing.assert_close(out["x"], tensor([1.1]))
    torch.testing.assert_close(out["weights"], tensor([0.625, 0.375]))
    torch.testing.assert_close(out["objectives"], f(out["x"], out["y"]))
    torch.testing.assert_close(out["residual"], tensor([-3.4, 2.4]).norm())
    assert all(not v.requires_grad for v in out.values())
    assert x.item() == 1. and not y.any()


@pytest.mark.parametrize("mode", ["cg", "neumann"])
def test_minimax_not_mean(mode):
    # y*=(x, 2x, -x). The worst loss is at least one on either side of x=1.
    solver = MORBiTSolver(lower, upper, n_epoch=240, step_size=0.05, inner_lr=1.,
                          dual_lr=0.05, mode=mode, eta=1., linear_steps=2)
    out = solver.solve(tensor([0.25]), tensor([0., 0., 0.]))
    torch.testing.assert_close(out["x"], tensor([1.]), atol=1e-6, rtol=0)
    torch.testing.assert_close(out["weights"], tensor([2/3, 1/3, 0.]), atol=1e-6, rtol=0)
    assert out["residual"] < 1e-6
    assert out["worst_loss"].item() == pytest.approx(1., abs=1e-6)
    mean_x = tensor([13/12])
    assert out["worst_loss"] < upper(mean_x, response(mean_x)).max()


def test_primal_and_simplex_projections():
    def f(x, y):
        return -x + x.new_tensor([0., 0., 100.])

    solver = MORBiTSolver(lower, f, n_epoch=1, step_size=1., project_x=lambda z: z.clamp(0., 1.))
    out = solver.solve(torch.tensor([0.8]), torch.zeros(3))
    torch.testing.assert_close(out["weights"], torch.tensor([0., 0., 1.]))
    torch.testing.assert_close(out["x"], torch.tensor([1.]))


def test_stochastic_neumann_independent_samples_and_full_evaluation():
    calls = []

    def sample_g(x, y):
        calls.append("lower")
        return lower(x, y)

    def sample_f(x, y):
        calls.append("upper")
        return upper(x, y) + 4.

    solver = MORBiTSolver(lower, upper, n_epoch=2, mode="neumann", linear_steps=3,
                          sample_lower=sample_g, sample_upper=sample_f)
    out = solver.solve(tensor([0.25]), tensor([0., 0., 0.]))
    # One response step, one mixed derivative, and three Hessian samples per round.
    assert calls.count("lower") == 10 and calls.count("upper") == 2
    torch.testing.assert_close(out["objectives"], upper(out["x"], out["y"]))
    assert out["worst_loss"] == out["objectives"].max()


def test_random_output_uses_the_lagged_lower_state():
    def g(x, y):
        return (y - x).square().sum() / 2

    def f(x, y):
        return torch.cat((x, x + 1))

    solver = MORBiTSolver(g, f, n_epoch=6, inner_lr=0.5, step_size=0.1,
                          dual_lr=0.1, output="random")
    for seed in range(8):
        generator = torch.Generator().manual_seed(seed)
        steps = torch.randint(6, (), generator=generator).item()
        out = solver.solve(tensor([1.]), tensor([0.]), generator=generator.manual_seed(seed))
        x, y, previous = 1., 0., 0.
        for _ in range(steps):
            x, y, previous = x - 0.1, (y + x) / 2, y
        torch.testing.assert_close(out["x"], tensor([x]))
        torch.testing.assert_close(out["y"], tensor([previous]))
        torch.testing.assert_close(out["weights"], tensor([0.5 - 0.05*steps, 0.5 + 0.05*steps]))


@pytest.mark.parametrize("options", [
    dict(inner_lr=0.), dict(dual_lr=float("inf")), dict(linear_steps=0), dict(mode="bad"),
    dict(output="average"), dict(sample_lower=lower), dict(sample_lower=lower, sample_upper=upper),
])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        MORBiTSolver(lower, upper, **options)


def test_bad_projection_and_nonpositive_curvature():
    x, y = tensor([0.25]), tensor([0., 0., 0.])
    with pytest.raises(ValueError, match="project_x"):
        MORBiTSolver(lower, upper, project_x=lambda z: z[0]).solve(x, y)
    with pytest.raises(ValueError, match="curvature"):
        MORBiTSolver(lambda x, y: -lower(x, y), upper).solve(x, y)
