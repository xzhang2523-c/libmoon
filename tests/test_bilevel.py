"""Numerical contracts for bilevel methods. See test_morbit.py for the minimax solver."""

import pytest
import torch

from libmoon.solver.bilevel import FORUMSolver, MOMLSolver, WCMHGDSolver, WCPenaltySolver


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


def lower(x, y):
    return (y - x).square().sum() / 2


def upper(x, y):
    return torch.stack(((y - 1).square().sum(), (y - 2).square().sum()))


def test_moml_differentiates_all_steps_and_refreshes_terminal_response():
    # After two steps y(x) = 2(1 - 0.75^2)x = 0.875x. No direct x dependence.
    solver = MOMLSolver(lambda x, y: lower(2 * x, y), upper, n_epoch=1, step_size=0.1,
                        inner_steps=2, inner_lr=0.25)
    out = solver.solve(tensor([0.]), tensor([0.]))
    torch.testing.assert_close(out["weights"], tensor([1., 0.]))
    torch.testing.assert_close(out["x"], tensor([0.175]))
    torch.testing.assert_close(out["y"], tensor([0.875 * 0.175]))
    torch.testing.assert_close(out["objectives"], upper(out["x"], out["y"]))


def test_forum_first_order_gap_correction():
    # At (0,1) the gap gradient is (-1,1). Eq. (10) gives nu = .25 + .5.
    def first_order(x, y):
        assert not torch.is_grad_enabled() or not y.grad_fn
        return lower(x, y)

    solver = FORUMSolver(first_order, lambda x, y: torch.cat((x, 2 * x)), n_epoch=1,
                         inner_steps=1, inner_lr=1., step_size=0.1, rho=0.25)
    out = solver.solve(tensor([0.]), tensor([1.]))
    torch.testing.assert_close(out["weights"], tensor([1., 0.]))
    torch.testing.assert_close(out["x"], tensor([-0.025]))
    torch.testing.assert_close(out["y"], tensor([0.925]))


@pytest.mark.parametrize("solver", [MOMLSolver, FORUMSolver])
def test_three_objectives_and_zero_gap(solver):
    def losses(x, y):
        return torch.cat((x, -x, 2 * x))

    out = solver(lower, losses, n_epoch=3).solve(tensor([0.]), tensor([0.]))
    torch.testing.assert_close(out["x"], tensor([0.]), atol=1e-7, rtol=0)
    assert out["weights"].min() >= 0
    assert out["weights"].sum().item() == pytest.approx(1.)


@pytest.mark.parametrize("mode", ["cg", "neumann"])
def test_wc_mhgd_implicit_response_and_preference_order(mode):
    x, y = tensor([1.5]), tensor([2.])
    solver = WCMHGDSolver(lower, upper, inner_steps=1, inner_lr=1., step_size=0.2,
                          u=4., n_epoch=60, linear_steps=2, mode=mode, eta=1.)
    out = solver.solve(x, y, [[1., 9.], [1., 1.], [9., 1.]])
    torch.testing.assert_close(out["x"][:, 0], tensor([1.75, 1.5, 1.25]), atol=1e-5, rtol=0)
    torch.testing.assert_close(out["y"], out["x"])
    torch.testing.assert_close(out["residual"], tensor([0., 0., 0.]))
    torch.testing.assert_close(x, tensor([1.5]))
    torch.testing.assert_close(y, tensor([2.]))
    assert all(not v.requires_grad for v in out.values())


def test_nonidentity_hessian_with_mixed_and_direct_partials():
    # g has Hessian diag(2, 4), y*=(2x,-x). Both upper derivatives equal 2+1-3=0.
    def g(x, y):
        return (y[0] - 2*x[0])**2 + 2*(y[1] + x[0])**2

    def f(x, y):
        s = y[0] - y[1] - 3*x[0]
        return torch.stack((s, s + 1))

    out = WCMHGDSolver(g, f, n_epoch=1, linear_steps=2).solve(
        tensor([1.]), tensor([0., 0.]), [1., 1.])
    torch.testing.assert_close(out["x"], tensor([[1.]]))


def test_ideal_changes_mhgd_qp():
    solver = WCMHGDSolver(lower, upper, n_epoch=1, inner_steps=1, inner_lr=1., u=4.)
    x = tensor([1.5])
    a = solver.solve(x, x, [1., 1.])
    b = solver.solve(x, x, [1., 1.], ideal=[-1., 0.])
    assert a["x"].item() == pytest.approx(1.5)
    assert b["x"].item() < 1.5


def test_mhgd_rejects_negative_curvature():
    solver = WCMHGDSolver(lambda x, y: -lower(x, y), upper, n_epoch=1)
    with pytest.raises(ValueError, match="curvature"):
        solver.solve(tensor([0.]), tensor([0.]), [1., 1.])


def test_wc_penalty_joint_update_and_slack_projection():
    # At the initial epigraph, errors vanish. Only the equality changes x and y.
    solver = WCPenaltySolver(lower, upper, n_epoch=1, step_size=0.1, u=2., v=3.)
    out = solver.solve(tensor([0.]), tensor([1.]), [1., 1.])
    torch.testing.assert_close(out["x"], tensor([[0.2]]))
    torch.testing.assert_close(out["y"], tensor([[0.8]]))
    torch.testing.assert_close(out["rho"], tensor([0.4]))
    torch.testing.assert_close(out["slack"], tensor([[0.5, 0.]]))
    solver = WCPenaltySolver(lower, upper, n_epoch=2, step_size=0.1, u=2., v=3.)
    out = solver.solve(tensor([0.]), tensor([1.]), [1., 1.])
    torch.testing.assert_close(out["slack"], tensor([[0.464, 0.]]))
    torch.testing.assert_close(out["rho"], tensor([0.432]))


def test_wc_penalty_non_strongly_convex_lower():
    def g(x, y):
        return lower(x, y[:2]) + y[2]**4 / 4

    def f(x, y):
        return upper(x, y[:1]) + (y[1] - x[0])**2 + y[2]**2

    solver = WCPenaltySolver(g, f, n_epoch=450, step_size=0.008, u=10., v=40.)
    out = solver.solve(tensor([1.5]), tensor([1.5, 1.5, 0.1]), [[1., 9.], [9., 1.]])
    assert out["x"][0, 0] > 1.65 and out["x"][1, 0] < 1.35
    assert out["residual"].max() < 0.01
    assert out["slack"].min() >= 0
    for i in range(2):
        torch.testing.assert_close(out["objectives"][i], f(out["x"][i], out["y"][i]))


@pytest.mark.parametrize("cls", [WCMHGDSolver, WCPenaltySolver])
def test_sampling_contract(cls):
    calls = []
    rng = torch.Generator().manual_seed(19)

    def sample_lower(x, y):
        calls.append("lower")
        return lower(x, y) + 0.01 * torch.randn((), generator=rng) * y.sum()

    def sample_upper(x, y):
        calls.append("upper")
        return upper(x, y) + torch.randn(2, generator=rng) * 0.01

    extra = dict(mode="neumann", inner_steps=2, linear_steps=3) if cls == WCMHGDSolver else {}
    solver = cls(lower, upper, n_epoch=2, sample_lower=sample_lower, sample_upper=sample_upper,
                 **extra)
    out = solver.solve(tensor([1.5]), tensor([1.5]), [1., 1.])
    assert calls.count("lower") == (12 if extra else 2)
    assert calls.count("upper") == (2 if extra else 3)
    torch.testing.assert_close(out["objectives"][0], upper(out["x"][0], out["y"][0]))


@pytest.mark.parametrize("bad", [[0., 1.], [-1., 1.], [1.], [float("nan"), 1.], []])
def test_invalid_preferences(bad):
    with pytest.raises(ValueError, match="prefs"):
        WCPenaltySolver(lower, upper).solve(tensor([0.]), tensor([0.]), bad)


def test_nonfinite_and_bad_contracts():
    x = tensor([0.])
    with pytest.raises(ValueError, match="n_epoch"):
        MOMLSolver(lower, upper, n_epoch=0)
    with pytest.raises(ValueError, match="beta"):
        FORUMSolver(lower, upper, beta=2.)
    with pytest.raises(ValueError, match="shape"):
        WCPenaltySolver(lambda x, y: y, upper).solve(x, x, [1., 1.])
    with pytest.raises(ValueError, match="ideal"):
        WCMHGDSolver(lower, upper).solve(x, x, [1., 1.], ideal=[0.])
    with pytest.raises(FloatingPointError):
        FORUMSolver(lower, upper).solve(x, tensor([float("inf")]))
