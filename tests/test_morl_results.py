"""Check ray geometry, PPO, episode totals and the published MORL records."""
import json

import numpy as np
import pytest
import torch

from scripts.morl_results import (BATCH, CANDIDATES, COUNT, ENDPOINTS, EVALUATIONS,
                                  EXTRA_UPDATES, RAYS, SEEDS, TASKS, UPDATES, VALIDATION_SEEDS)
from scripts.morl_results.four_gpu import assignments
from scripts.morl_results.replay import replay
from scripts.morl_results.pmgda import actor_advantage, direction, select
from scripts.morl_results.report import ROOT, draw, read_records, summarize, table
from scripts.morl_results.train import Moments, active_objective, evaluate, log_density, optimize, train
from libmoon.solver.morl.pgmorl_ppo import PGMorlActorCritic


def records():
    return read_records(ROOT, "returns")


@pytest.mark.parametrize("task", TASKS)
def test_pref_rays_are_the_actual_weights_in_raw_units(task):
    from matplotlib.figure import Figure
    ax = Figure().subplots()
    mean = np.array([[10 * i, 20 - i] for i in range(6)])
    draw(ax, task, {m: (mean, np.full((6, 2), 0.25)) for m in ("ls", "mtche", "pmgda")})
    dashed = [line for line in ax.lines if line.get_linestyle() == "--"]
    assert ax.get_aspect() == 1.0
    assert len(dashed) == len(RAYS[task]) == 6
    endpoints = np.arctan2(*np.asarray(ENDPOINTS[task])[:, ::-1].T)
    expected = np.linspace(*endpoints, num=6)
    for line, ray, theta in zip(dashed, RAYS[task], expected):
        start, end = line.get_xydata()
        np.testing.assert_array_equal(start, [0, 0])
        np.testing.assert_allclose(end / end.sum(), ray)
        assert np.arctan2(end[1], end[0]) == pytest.approx(theta)
    curves = [line for line in ax.lines if line.get_marker() in ("o", "D")]
    assert len(curves) == 3
    for curve in curves:
        np.testing.assert_array_equal(curve.get_xydata(), mean)


def test_mtche_maximizes_the_smallest_return_to_weight_ratio():
    # 60 / 0.8 < 40 / 0.2 even though the second raw return is smaller.
    assert active_objective(np.array([60, 40]), np.array([.8, .2])) == 0
    assert active_objective(np.array([60, 40]), np.array([.2, .8])) == 1
    for w in ((0, 1), (1, 0)):
        assert active_objective(np.array([-2, -1]), np.asarray(w)) == np.argmax(w)


def test_four_gpu_shards_cover_all_unique_jobs():
    for stage in ("fit", "tune", "continue"):
        shards = assignments(stage, 36)
        tasks = [job for shard in shards for job in shard]
        seeds = VALIDATION_SEEDS if stage == "tune" else SEEDS
        sigmas = CANDIDATES if stage == "tune" else (None,)
        expected = {(t, i, s, v) for t in TASKS for i in range(COUNT)
                    for s in seeds for v in sigmas}
        assert len(tasks) == len(expected)
        assert set(tasks) == expected
    assert not (set(VALIDATION_SEEDS) & set(SEEDS))


@pytest.mark.parametrize("sigma", CANDIDATES)
def test_correction_matches_independent_lp(sigma):
    from scipy.optimize import linprog
    rng = np.random.default_rng(234)
    for task in TASKS:
        for ray in RAYS[task]:
            # Non-unit, nonorthogonal gradients catch scale and ascent sign errors.
            j = rng.normal(size=(2, 11)) * np.array([[1.], [5.]])
            r = np.array([60., 250.])
            u = np.asarray(ray) / np.linalg.norm(ray)
            n = np.array([-u[1], u[0]])
            if n @ r < 0:
                n *= -1
            if abs(n @ r) < .02 * np.linalg.norm(r):
                continue
            alpha, achieved = direction(j @ j.T, r, ray, sigma)
            v = alpha @ j
            normal = n @ j
            assert normal @ v <= -sigma * np.linalg.norm(normal) + 1e-8
            assert achieved == pytest.approx(-normal @ v / np.linalg.norm(normal))
            cols = np.vstack([j, -normal])
            cols /= np.linalg.norm(cols, axis=1, keepdims=True)
            A = np.column_stack((np.vstack([-j, normal]) @ cols.T, [1., 1., 0.]))
            sol = linprog([0, 0, 0, -1], A_ub=A, b_ub=[0, 0, -sigma * np.linalg.norm(normal)],
                          A_eq=[[1, 1, 1, 0]], b_eq=[1], bounds=[(0, None)]*3+[(None, None)])
            assert sol.success
            assert (j @ v).min() == pytest.approx(-sol.fun, abs=1e-8)


def test_prediction_is_tangent_and_corrects_toward_positive_ray():
    for task in TASKS:
        ray = np.array(RAYS[task][1])
        v, decrease = direction(np.eye(2), 100 * ray, ray, .95)
        assert decrease is None
        assert np.all(v >= 0)
        np.testing.assert_allclose(v / v.sum(), ray)
        v, decrease = direction(np.eye(2), -ray, ray, .95)
        assert decrease >= .95 - 1e-8 and v @ ray > 0


def test_gae_mixture_preserves_objective_units_and_excludes_critic():
    torch.manual_seed(12)
    model = PGMorlActorCritic(3, [-1.], [1.], 2)
    x, z, a = torch.randn(8, 2, 3), torch.randn(8, 2, 1), torch.randn(8, 2, 2)
    args = ([50, 180], RAYS["Swimmer"][3], .95)
    lhs, decrease = actor_advantage(model, x, z, a, [2., 8.], *args)
    rhs, _ = actor_advantage(model, x, z, a * torch.tensor([2., 8.]), [1., 1.], *args)
    torch.testing.assert_close(lhs, rhs)
    assert decrease >= .95 - 1e-8
    assert all(p.grad is None for p in model.parameters())


def test_two_value_targets_keep_time_environment_and_objective_order(monkeypatch):
    # Opposite targets must push the two value outputs in opposite directions.
    monkeypatch.setattr("scripts.morl_results.train.EPOCHS", 1)
    monkeypatch.setattr("scripts.morl_results.train.BATCH", 6)
    model = PGMorlActorCritic(2, [-1], [1], 2)
    with torch.no_grad():
        for parameter in model.critic.parameters():
            parameter.zero_()
    x = torch.zeros(2, 3, 2)
    latent = torch.zeros(2, 3, 1)
    target = torch.tensor([1., -2.]).expand(2, 3, 2).clone()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    optimize(model, opt, x, latent, torch.ones_like(latent), target)
    bias = model.critic[-1].bias.detach()
    assert bias[0] > 0 and bias[1] < 0
    torch.testing.assert_close(bias[0] * -2, bias[1])
    with pytest.raises(ValueError, match="one value target"):
        optimize(model, opt, x, latent, torch.ones_like(latent), target[:, :, :1])


def test_moments_match_a_single_batch():
    obs = np.arange(39).reshape(13, 3)
    stats = Moments(3)
    for batch in np.array_split(obs, 5):
        stats.update(batch)
    np.testing.assert_allclose(stats.mean, obs.mean(axis=0))
    np.testing.assert_allclose(stats.var, obs.var(axis=0))
    np.testing.assert_allclose(stats.transform(obs), (obs - stats.mean) / obs.std(axis=0),
                               atol=1e-6)


@pytest.mark.parametrize("terminated", [False, True])
def test_total_is_the_sum_of_both_raw_rewards_including_last_step(terminated):
    class Episode:
        def reset(self, seed):
            self.i = 0
            return np.zeros(2), {}

        def step(self, action):
            self.i += 1
            end = self.i == 3
            return np.zeros(2), np.array([self.i, -2.]), end and terminated, end and not terminated, {}

    model = PGMorlActorCritic(2, [-1], [1], 1)
    assert evaluate(Episode(), model, Moments(2), 0) == {"returns": [6, -6], "length": 3}


def test_log_ratio_matches_squashed_policy():
    model = PGMorlActorCritic(3, [-2, -1], [2, 1], 1)
    x, z = torch.randn(8, 3), torch.randn(8, 2)
    with torch.no_grad():
        old, full = log_density(model, x, z), model.log_probability(x, z)
        model.log_std.add_(0.1)
        model.actor[-1].bias.add_(0.1)
        torch.testing.assert_close(log_density(model, x, z) - old,
                                   model.log_probability(x, z) - full, atol=5e-6, rtol=1e-5)


def test_report_matches_training_grid_and_seed_level_statistics():
    runs = records()
    validation = json.loads((ROOT / "validation.json").read_text(encoding="utf-8"))
    sigma, scores = select(validation["validation"])
    assert sigma == validation["sigma"]
    result = summarize(runs, sigma)
    base = read_records(ROOT, "initial")
    summarize(base, sigma, continued=False)
    assert len(runs) == len(base) == 162
    assert all(r["steps"] == (UPDATES + EXTRA_UPDATES) * BATCH for r in runs)
    for task in TASKS:
        for method in ("ls", "mtche", "pmgda"):
            for i, w in enumerate(RAYS[task]):
                subset = [r for r in runs if r["environment"] == f"MO-{task}-v2"
                          and r["method"] == method and np.allclose(r["weights"], w)]
                assert sorted(r["seed"] for r in subset) == [0, 1, 2]
                a = np.asarray([[e["returns"] for e in r["evaluations"]] for r in subset])
                assert a.shape == (3, 10, 2)
                mean, sd = result[task][method]
                np.testing.assert_allclose(mean[i], a.mean(axis=(0, 1)), atol=1e-10)
                np.testing.assert_allclose(sd[i], a.mean(axis=1).std(axis=0, ddof=1))
    assert table(result, sigma, scores) in (ROOT / "README.md").read_text(encoding="utf-8")
    assert "](morl/)" in (ROOT.parents[1] / "README.md").read_text(encoding="utf-8")


def test_reject_incomplete_duplicate_or_mislabeled_experiments():
    rows = records()
    sigma = next(r["sigma"] for r in rows if r["method"] == "pmgda")
    with pytest.raises(ValueError, match="Missing"):
        summarize(rows[:-1], sigma)
    with pytest.raises(ValueError, match="duplicate"):
        summarize(rows + [rows[0]], sigma)
    for change in ({"weights": [.5, .5]}, {"steps": BATCH * (UPDATES - 1)},
                   {"evaluations": rows[0]["evaluations"][1:]}, {"xml_sha256": ""}):
        with pytest.raises(ValueError):
            summarize([dict(rows[0], **change), *rows[1:]], sigma)
    interior = next(row for row in rows if row["method"] == "mtche")
    interior["active"][0] ^= 1
    with pytest.raises(ValueError, match="selection mismatch"):
        summarize(rows, sigma)
    interior["active"][0] ^= 1
    rows[0]["evaluations"][0]["returns"][0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        summarize(rows, sigma)


def test_validation_pools_held_out_seeds_once_and_uses_one_sigma():
    validation = json.loads((ROOT / "validation.json").read_text(encoding="utf-8"))
    rows = validation["validation"]
    assert len(rows) == 216
    winner, scores = select(rows)
    assert winner == validation["sigma"]
    for candidate in CANDIDATES:
        independent = []
        for task in TASKS:
            data = [r for r in rows if r["sigma"] == candidate and r["task"] == task]
            assert len(data) == 12 and {r["seed"] for r in data}.isdisjoint(SEEDS)
            ends = np.array(ENDPOINTS[task])
            radius = max(np.hypot(*ends[0]), np.hypot(*ends[1]))
            values = []
            for record in data:
                unit = np.array(record["weights"]) / np.linalg.norm(record["weights"])
                returns = np.array([e["returns"] for e in record["evaluations"]]).mean(axis=0)
                projection = float(unit @ returns)
                off_ray = np.linalg.norm(returns - unit * projection)
                values.append((projection - 8 * off_ray) / radius)
            independent.append(np.mean(values))
        np.testing.assert_allclose(scores[candidate], [*independent, np.mean(independent)])
    assert scores[winner][-1] == max(v[-1] for v in scores.values())
    assert all(row["sigma"] == winner for row in records() if row["method"] == "pmgda")
    with pytest.raises(ValueError):
        select(rows[1:])
    with pytest.raises(ValueError):
        select([*rows, rows[0]])
    with pytest.raises(ValueError):
        select([dict(rows[0], seed=0), *rows[1:]])


def test_pmgda_audit_rejects_sigma_changes_and_invalid_corrections():
    rows = records()
    sample = next(row for row in rows if row["method"] == "pmgda"
                  and any(v is not None for v in row["decrease"]))
    sigma = sample["sigma"]
    sample["sigma"] = next(v for v in CANDIDATES if v != sigma)
    with pytest.raises(ValueError, match="sigma"):
        summarize(rows, sigma)
    sample["sigma"] = sigma
    index = next(i for i, v in enumerate(sample["decrease"]) if v is not None)
    sample["decrease"][index] = 0.
    with pytest.raises(ValueError, match="Eq. 14"):
        summarize(rows, sigma)


@pytest.mark.integration
@pytest.mark.parametrize("method,ray", [("ls", 0), ("mtche", 2), ("pmgda", 5)])
def test_train_and_replay_policy(tmp_path, method, ray, monkeypatch):
    pytest.importorskip("gymnasium")
    pytest.importorskip("mujoco")
    train(("Swimmer", ray, 1, EVALUATIONS, tmp_path), method=method, sigma=.95)
    path = tmp_path / f"Swimmer-{ray}-1.json"
    run = json.loads(path.read_text(encoding="utf-8"))
    assert run["weights"] == list(RAYS["Swimmer"][ray])
    if method == "mtche":
        assert len(run["active"]) == EVALUATIONS
        for i, ((x, y, length), chosen) in enumerate(zip(run["selection"], run["active"])):
            assert length == 500  # Beyond the 256-step training rollout.
            a, b = RAYS["Swimmer"][ray]
            assert chosen == (0 if x / a <= y / b else 1)
            if i:
                assert [x, y] == run["evaluations"][i - 1]["returns"]
    assert len(run["evaluations"]) == EVALUATIONS
    actual = replay(path)
    assert actual["length"] == 500
    np.testing.assert_allclose(actual["returns"], run["evaluations"][-1]["returns"])
    if method != "ls":
        monkeypatch.setattr("scripts.morl_results.train.UPDATES", EVALUATIONS)
        extra = tmp_path / "continued"
        extra.mkdir()
        train(("Swimmer", ray, 1, EVALUATIONS, extra), initial=tmp_path, method=method, sigma=.95)
        warm = json.loads((extra / path.name).read_text(encoding="utf-8"))
        assert warm["continuation"]["initial_steps"] == EVALUATIONS * BATCH
        assert warm["evaluations"][-1]["update"] == 2 * EVALUATIONS
        np.testing.assert_allclose(replay(extra / path.name)["returns"],
                                   warm["evaluations"][-1]["returns"])
        with np.load(path.with_suffix(".npz")) as old, np.load(extra / path.with_suffix(".npz").name) as new:
            for key in ("mean", "var"):
                np.testing.assert_array_equal(old[key], new[key])
