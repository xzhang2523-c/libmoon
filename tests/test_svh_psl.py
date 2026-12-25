"""Stein variational hypernetworks on differentiable and expensive objectives."""

import numpy as np
import pytest
import torch

from libmoon.solver.psl import svh_loss
from libmoon.util import get_problem


@pytest.mark.parametrize("local", [True, False])
def test_backward_matches_explicit_particle_update(local):
    # Unequal widths and different active coordinates give an asymmetric local kernel.
    f = torch.tensor([[0.1, 0.6], [0.4, 0.4], [0.9, 0.5]], dtype=torch.double, requires_grad=True)
    prefs = f.new_tensor([[1, 9], [3, 1], [1, 1]])
    z = f.new_tensor([-0.1, -0.1])
    loss = svh_loss(f, prefs, z, alpha=0.2, local=local)
    actual, = torch.autograd.grad(loss, f)
    target = torch.zeros_like(f)
    rows = f.detach()
    r = prefs / prefs.sum(1, keepdim=True)
    active = ((rows - z) * r).argmax(1)
    median = torch.pdist(rows).median()
    for i in range(len(rows)):
        for j in range(len(rows)):
            diff = rows[i] - rows[j]
            if local:
                a = active[i]
                diff[1 - a] = 0
                width = torch.pdist(rows[:, a, None]).median()
            else:
                width = median
            k = torch.exp(-0.5 * diff.square().sum() / width.square())
            target[j, active[j]] += k * r[j, active[j]]
            repulsion = 0.2 * k * diff / width.square()
            target[i] -= repulsion
            target[j] += repulsion
    torch.testing.assert_close(actual, target / len(rows) ** 2)


def test_repulsion_increases_separation_and_ties_are_finite():
    f = torch.tensor([[0.2, 0.1], [0.4, 0.1]], requires_grad=True)
    weights = torch.ones_like(f)
    term = svh_loss(f, weights, alpha=0.1) - svh_loss(f, weights, alpha=0)
    delta, = torch.autograd.grad(term, f)
    assert delta[0, 0] > 0 > delta[1, 0]
    for local in [False, True]:
        tied = torch.ones((5, 3), requires_grad=True)
        svh_loss(tied, torch.ones_like(tied), local=local).backward()
        assert torch.isfinite(tied.grad).all()


@pytest.mark.parametrize("kwargs", [dict(alpha=-0.1), dict(alpha=np.nan), dict(ideal=[0.0])])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        svh_loss(torch.ones(3, 2), torch.ones(3, 2), **kwargs)


def test_invalid_particles():
    f = torch.ones((2, 2))
    for r in (torch.ones(2), -f, f * 0, f * np.nan):
        with pytest.raises(ValueError):
            svh_loss(f, r)
    with pytest.raises(ValueError):
        svh_loss(f[:1], f[:1])
    with pytest.raises(FloatingPointError):
        svh_loss(f * np.inf, f)


def test_direct_differentiable_psl_updates_parameters():
    from libmoon.solver.psl.core_psl import BasePSLSolver

    problem = get_problem("VLMOP2", n_var=2)
    solver = BasePSLSolver(problem, solver_name="svh_psl", batch_size=8, epoch=4, device="cpu")
    before = [p.detach().clone() for p in solver.model.parameters()]
    model, losses = solver.solve()
    assert len(losses) == 4 and np.isfinite(losses).all()
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    with torch.no_grad():
        x = model(torch.eye(2))
        assert x.shape == (2, 2)
        assert np.all(x.numpy() >= problem.lbound) and np.all(x.numpy() <= problem.ubound)
        assert torch.isfinite(problem.evaluate(x)).all()


def test_budget_replay_and_predict(monkeypatch):
    pytest.importorskip("botorch")
    from libmoon.solver.psl import SVHPSLSolver

    problem = get_problem("VLMOP2", n_var=2)
    init = np.random.default_rng(36).random((6, 2))
    evaluate = problem.evaluate
    calls = []

    def counted(x):
        calls.append(len(x))
        return evaluate(x)

    monkeypatch.setattr(problem, "evaluate", counted)
    solver = SVHPSLSolver(problem, init, 9, 2, seed=5, n_steps=4, n_candidate=8, n_pref_update=4)
    with pytest.raises(RuntimeError):
        solver.predict([[1, 1]])
    torch_state, np_state = torch.random.get_rng_state(), np.random.get_state()
    out = solver.solve()
    assert torch.equal(torch_state, torch.random.get_rng_state())
    np.testing.assert_equal(np_state, np.random.get_state())
    assert calls == [6, 2, 1]
    assert list(out["hv"]) == [6, 8, 9]
    assert np.all(np.diff(list(out["hv"].values())) >= -1e-10)
    assert out["training_losses"].shape == (2, 4)
    assert np.isfinite(out["training_losses"]).all()
    np.testing.assert_allclose(out["y"], evaluate(out["x"]), atol=1e-7)
    np.testing.assert_allclose(out["x"][:6], problem.lbound + init * (problem.ubound - problem.lbound))
    x = solver.predict([[1, 0], [0, 1], [2, 2]])
    assert x.shape == (3, 2)
    assert (x >= problem.lbound).all() and (x <= problem.ubound).all()
    np.testing.assert_allclose(x[2], solver.predict([[1, 1]])[0])
    for invalid in ([[1, -1]], [[np.nan, 0]], [[0, 0]], [[1, 2, 3]], []):
        with pytest.raises(ValueError):
            solver.predict(invalid)
    assert calls == [6, 2, 1]
    again = solver.solve()
    np.testing.assert_allclose(again["x"], out["x"], atol=1e-10)
    np.testing.assert_allclose(again["training_losses"], out["training_losses"])


def test_initial_only_and_invalid_training_budgets():
    pytest.importorskip("botorch")
    from libmoon.solver.psl import SVHPSLSolver

    p = get_problem("VLMOP2", n_var=2)
    init = [[0.2, 0.1], [0.6, 0.8]]
    with pytest.raises(ValueError):
        SVHPSLSolver(p, init, 4, 2, n_candidate=1)
    with pytest.raises(ValueError):
        SVHPSLSolver(p, init, 4, 2, alpha=-1)
    solver = SVHPSLSolver(p, init, 2, 2)
    result = solver.solve()
    assert list(result["hv"]) == [2]
    with pytest.raises(RuntimeError):
        solver.predict([[0.2, 0.8]])


def test_conditional_workflow_replays_stein_updates():
    from libmoon.solver.psl.workflow import ConditionalPSLWorkflow

    p = get_problem("VLMOP2", n_var=2)
    options = dict(identity="vlmop2-svh", seed=237, rule="svh_psl", batch_size=8)
    solver = ConditionalPSLWorkflow(p, **options)
    assert solver.step()["objective_vector_evaluations"] == 8
    checkpoint = solver.state_dict()
    assert checkpoint["config"]["rule"] == "svh_psl"
    prefs = [[0.1, 0.9], [0.9, 0.1]]
    expected = solver.step()
    replay = ConditionalPSLWorkflow(p, **options)
    replay.load_state_dict(checkpoint)
    assert expected == replay.step()
    np.testing.assert_array_equal(solver.generate(prefs), replay.generate(prefs))
    with pytest.raises(ValueError, match="checkpoint contract"):
        ConditionalPSLWorkflow(p, **options, svh_alpha=0.2).load_state_dict(checkpoint)
    with pytest.raises(ValueError, match="SVH"):
        ConditionalPSLWorkflow(p, identity="invalid", rule="svh_psl", batch_size=1)
