"""Behavioral and numerical checks for online and offline SPREAD."""

import numpy as np
import pytest
import torch

from libmoon import benchmark
from libmoon.problem import ManyObjective
from libmoon.solver.gradient import SPREADSolver
from libmoon.solver.gradient.methods.spread_solver import (
    _archive,
    _mgd,
    _perturbation,
    _repulsion,
    _schedule,
)
from libmoon.solver.offline import DOMOO, OfflineSPREAD
from libmoon.solver.psl import DOMOO as PSLDOMOO
from libmoon.util import get_problem


SHORT = dict(n_epoch=4, width=16, depth=1, train_steps=6, train_size=24, seed=8)


def test_min_norm_common_descent_and_perturbation():
    jac = torch.tensor(
        [[[2.0, 0.0], [0.0, 1.0]], [[2.0, 0.0], [-3.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]],
        dtype=torch.double,
    )
    g = _mgd(jac)
    torch.testing.assert_close(g[0], g.new_tensor([0.4, 0.8]))
    torch.testing.assert_close(g[1:], torch.zeros_like(g[1:]))
    delta = g.new_tensor([-1.0, 0.0])
    change = _perturbation(jac, g, delta, 0.5)
    assert torch.all((jac * (g + change)[:, None]).sum(-1) >= -1e-12)
    assert change[0, 0].item() == pytest.approx(-0.2)


def test_schedule_and_objective_space_repulsion():
    y = torch.tensor([[0.0, 0.0], [0.0, 0.5]], dtype=torch.double, requires_grad=True)
    beta, alpha = _schedule(8, y)
    assert ((beta > 0) & (beta < 1)).all()
    torch.testing.assert_close(alpha, (1 - beta).cumprod(0))
    energy = _repulsion(y, 0.5)
    assert energy.item() == pytest.approx(np.exp(-1.0))
    grad = torch.autograd.grad(energy, y)[0]
    assert _repulsion(y - 0.01 * grad, 0.5) < energy
    assert _repulsion(y.flip(0), 0.5).item() == pytest.approx(energy.item())


def test_crowding_keeps_extremes_and_excludes_dominated():
    points = torch.tensor([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0], [1.0, 1.0]])
    chosen = _archive(points, points, 2)
    assert {tuple(row) for row in chosen.tolist()} == {(0.0, 1.0), (1.0, 0.0)}


@pytest.mark.parametrize("name", ["ZDT1", "VLMOP1", "VLMOP2"])
def test_online_determinism_and_accounting(name):
    problem = get_problem(name, n_var=3)
    x = torch.full((5, 3), 0.35, dtype=torch.double)
    source = x.clone()
    x[0, 0] = source[0, 0] = 0  # ZDT1 derivative is singular here.
    wrapped = benchmark.RecordedProblem(problem)
    solver = SPREADSolver(wrapped, **SHORT)
    state = torch.random.get_rng_state()
    first = solver.solve(x)
    assert wrapped.attempted_points == first["point_evaluations"]
    assert first["point_evaluations"] > len(x) * (1 + SHORT["n_epoch"])
    assert first["population_indices"][-1] == len(wrapped.y) - 1
    observed = [wrapped.y[i] for i in first["population_indices"]]
    np.testing.assert_array_equal(observed[:-1], first["y_history"])
    np.testing.assert_array_equal(observed[-1], first["y"])
    np.testing.assert_allclose(first["y"], problem.evaluate(first["x"]), atol=1e-12)
    assert first["x"].shape == (5, 3) and np.isfinite(first["denoising_loss"]).all()
    assert np.all(first["x"] >= problem.lbound) and np.all(first["x"] <= problem.ubound)
    torch.testing.assert_close(x, source)
    torch.testing.assert_close(torch.random.get_rng_state(), state)
    second = SPREADSolver(problem, record_history=False, **SHORT).solve(x)
    np.testing.assert_array_equal(second["x"], first["x"])
    assert second["hv_history"] == [] and second["y_history"] == []


def test_many_objectives_and_no_guidance_noise():
    p = ManyObjective("DTLZ2", n_obj=3, n_var=4)
    x = torch.rand(4, 4, generator=torch.Generator().manual_seed(9))
    out = SPREADSolver(p, repulsion=0, rho=0, **SHORT).solve(x)
    assert out["y"].shape == (4, 3)
    np.testing.assert_allclose(out["y"], p.evaluate(out["x"]), atol=2e-6)


@pytest.mark.parametrize(
    "setting",
    [
        {"sigma": 0},
        {"rho": 1},
        {"train_steps": 0},
        {"inner_steps": -1},
        {"width": 11},
        {"hv_ref": [1]},
    ],
)
def test_invalid_parameters(setting):
    with pytest.raises(ValueError):
        SPREADSolver(get_problem("VLMOP2"), **setting)


def test_offline_frozen_data_and_no_oracle_access(monkeypatch):
    assert DOMOO is PSLDOMOO
    p = get_problem("VLMOP2", n_var=3)
    x = np.random.default_rng(2).uniform(-1, 1, (60, 3))
    y = p.evaluate(x)
    model = OfflineSPREAD([p.lbound, p.ubound], surrogate_steps=12, **SHORT)
    with pytest.raises(RuntimeError, match="fit"):
        model.select(4)
    monkeypatch.setattr(p, "evaluate", lambda _: pytest.fail("online query during offline fit"))
    state = torch.random.get_rng_state()
    model.fit(x, y)
    first = model.select(5)
    x.fill(np.nan)
    y.fill(np.nan)
    second = model.select(5)
    torch.testing.assert_close(torch.random.get_rng_state(), state)
    np.testing.assert_array_equal(first["x"], second["x"])
    np.testing.assert_allclose(first["y_pred"], model.evaluate(torch.from_numpy(first["x"])))
    assert first["true_evaluations"] == 0 and first["surrogate_evaluations"] > 0
    assert "y" not in first
    with pytest.raises(ValueError):
        model.fit(x, y)
    with pytest.raises(RuntimeError):
        model.select(5)


def test_full_benchmark_replay(tmp_path):
    config = benchmark.default_config()
    config.update(methods=["spread"], particles=4, epochs=3, seeds=[1], front_samples=25)
    config["problems"] = [dict(name="VLMOP2", n_var=3, hv_ref=[1.1, 1.1])]
    out = tmp_path / "spread"
    (record,) = benchmark.run_benchmark(config, out, device="cpu")
    assert record["status"] == "completed", record["error"]
    assert record["point_evaluations"] > 256
    assert len(record["population_indices"]) == 4
    assert benchmark.verify_benchmark(out)["replay"] == "passed"
