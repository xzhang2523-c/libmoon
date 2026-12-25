import json

import numpy as np
import pytest
import torch

pytest.importorskip("botorch.acquisition.multi_objective.logei")

from libmoon.solver.mobo.smog import SMOGTrainer, _GP
from libmoon.solver.mobo.unified_workflow import run_mobo, resume_mobo


def objectives(x):
    return np.column_stack([x[:, 0] ** 2, (x[:, 0] - 0.8) ** 2])


X = np.linspace(0.0, 1.0, 6)[:, None]
TASKS = [dict(unit_x=X, y=objectives(X)), dict(unit_x=X, y=objectives(X - 0.2))]
CONTRACT = dict(identity="smog-test", n_obj=2, bounds=[[0.0], [1.0]], reference=[1.2, 1.2])
OPTIONS = dict(
    meta_tasks=TASKS,
    fit_steps=6,
    fit_restarts=2,
    mc_samples=8,
    raw_samples=8,
    num_restarts=2,
    maxiter=6,
)


def test_prior_matches_equation_six_including_cross_objective_uncertainty():
    x = torch.tensor(X[:3])
    y = torch.tensor(objectives(X[:3]))
    source = _GP(x, y)
    with torch.no_grad():
        source.corr.fill_(1.5)
        source.chol, source.alpha, _ = source.condition()
        model = _GP(x, y, [source])
        model.weights.copy_(torch.tensor([[2.0, -0.5]]))
        query = x + 0.07
        mean, cov = source.predict(query)
        expected = torch.diag(model.weights.flatten().repeat(len(query)))
        mu, kernel = model.prior(query)
        assert abs(cov[0, 1]) > 1e-5
        torch.testing.assert_close(mu, expected @ mean)
        torch.testing.assert_close(kernel, model.kernel(query, query) + expected @ cov @ expected)
        assert torch.linalg.eigvalsh(kernel).min() > 0
        model.weights.zero_()
        mu, kernel = model.prior(query)
        torch.testing.assert_close(mu, torch.zeros_like(mean))
        torch.testing.assert_close(kernel, model.kernel(query, query))


def test_source_models_frozen_and_query_gradients_live():
    trainer = SMOGTrainer(OPTIONS, seed=13)
    x, y = torch.tensor(X), torch.tensor(objectives(X))
    first = trainer(x[:2], -y[:2])
    snapshot = [p.clone() for p in trainer.sources[0].parameters()]
    second = trainer(x, -y)
    assert first.gp.sources[0] is second.gp.sources[0]
    for p, expected in zip(trainer.sources[0].parameters(), snapshot):
        torch.testing.assert_close(p, expected)
        assert not p.requires_grad
    query = x.reshape(3, 2, 1).requires_grad_()
    posterior = second.posterior(query)
    assert posterior.mean.shape == (3, 2, 2)
    assert (posterior.variance > 0).all()
    (g,) = torch.autograd.grad(posterior.mean.sum() + posterior.variance.sum(), query)
    assert torch.isfinite(g).all() and g.abs().sum() > 0


def test_transfer_changes_predictions():
    x = torch.tensor(X)
    y = torch.tensor(objectives(X))
    a = SMOGTrainer(OPTIONS, 2)(x[:1], -y[:1])
    other = dict(OPTIONS, meta_tasks=[dict(unit_x=X, y=objectives(1 - X))])
    b = SMOGTrainer(other, 2)(x[:1], -y[:1])
    assert not torch.allclose(a.posterior(x).mean, b.posterior(x).mean)


@pytest.mark.parametrize(
    "tasks",
    [
        [],
        None,
        [dict(unit_x=[[2]], y=[[0, 0]])],
        [dict(unit_x=[[0.3]], y=[[np.nan, 0]])],
        [dict(unit_x=[[0.3]], y=[[1.0]])],
    ],
)
def test_reject_metadata_before_charging_target(tmp_path, tasks):
    with pytest.raises(ValueError, match="SMOG"):
        run_mobo(
            lambda _: pytest.fail("unexpected query"),
            method="smog",
            **CONTRACT,
            output=tmp_path / "run",
            initial_design=[[0.4], [0.6]],
            budget=4,
            batch=1,
            seed=3,
            solver_options=dict(OPTIONS, meta_tasks=tasks),
        )
    assert not (tmp_path / "run").exists()


def test_qlogehvi_batch_budget_and_deterministic_resume(tmp_path):
    args = dict(
        **CONTRACT,
        method="smog",
        seed=7,
        batch=2,
        budget=5,
        initial_design=[[0.2], [0.55]],
        solver_options=OPTIONS,
    )
    full = run_mobo(objectives, **args, output=tmp_path / "full")
    calls = []

    def record(x):
        calls.extend(x.tolist())
        return objectives(x)

    prefix = run_mobo(record, **args, output=tmp_path / "part", stop_after=4)
    assert prefix["charged"] == len(calls) == 4
    resumed = resume_mobo(record, prefix["checkpoint"], **CONTRACT, output=tmp_path / "resumed")
    assert resumed["method"] == "smog" and resumed["charged"] == len(calls) == 5
    state = json.loads((tmp_path / "full" / "checkpoint.json").read_text())["state"]
    np.testing.assert_array_equal(calls, state["x"])
    assert resumed["primary_hv"] == full["primary_hv"]
    np.testing.assert_array_equal(
        state["config"]["solver_options"]["meta_tasks"][0]["y"], objectives(X)
    )


def test_three_objective_posterior_matches_dense_joint_conditioning():
    y = np.column_stack([objectives(X), X[:, 0] ** 3])
    options = dict(OPTIONS, meta_tasks=[dict(unit_x=X, y=y)])
    x = torch.tensor(X[:3])
    gp = SMOGTrainer(options, 5)(x, -torch.tensor(y[:3])).gp
    query = torch.tensor(X[2:4]) + 0.07
    mean, cov = gp.predict(query)
    joint_mean, joint_cov = gp.prior(torch.cat([x, query]))
    n = len(x) * gp.m
    noisy = joint_cov[:n, :n] + (gp.log_noise.exp().square().repeat(len(x)) + 1e-7).diag()
    w = torch.linalg.solve(noisy, joint_cov[:n, n:]).T
    torch.testing.assert_close(mean, joint_mean[n:] + w @ (gp.y - joint_mean[:n]))
    torch.testing.assert_close(cov, joint_cov[n:, n:] - w @ joint_cov[:n, n:])
