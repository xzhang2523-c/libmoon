"""Analytic checks for the area metric and its client radar integration."""

from pathlib import Path
import json
import runpy

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from libmoon.metrics import compute_indicators, compute_radar_coverage
from libmoon.metrics.radar import _radar_geometry
from libmoon.problem.federated_data import ImageTasks
from libmoon.util import get_problem
from libmoon.visulization.federated import client_radar


ROOT = Path(__file__).resolve().parents[1]


def test_area_and_edge_intersection():
    assert compute_radar_coverage(np.zeros((2, 4))) == 0
    assert compute_radar_coverage(np.ones((1, 100))) == 1
    assert compute_radar_coverage(torch.full((2, 40), .5, requires_grad=True)) == .25
    # The two edges cross at (1/3, 1/3) in each quadrant. Connecting only
    # spoke maxima would incorrectly give 1. Summing both areas also gives 1.
    model = [1., .5, 1., .5]
    other = [.5, 1., .5, 1.]
    union = compute_radar_coverage([model, other])
    assert union == pytest.approx(2 / 3)
    assert compute_radar_coverage([other, model, model, np.full(4, .1)]) == pytest.approx(union)
    assert compute_radar_coverage([[1, 0, 1, 0], [0, 1, 0, 1]]) == 0
    assert compute_radar_coverage([[0, 1, 1], [2/3, 0, 1/3]]) == pytest.approx(11/27)


def test_area_order_and_boundary():
    assert compute_radar_coverage([[1, 1, 0, 0]]) == .25
    rng = np.random.default_rng(32)
    for n in (3, 6, 40, 100):
        rows = rng.uniform(size=(8, n))
        single = np.mean(rows[0] * np.roll(rows[0], 1))
        assert compute_radar_coverage(rows[:1]) == pytest.approx(single)
        score, pts = _radar_geometry(rows)
        assert single <= score <= 1
        assert score == pytest.approx(compute_radar_coverage(np.roll(rows[::-1, ::-1], 1, 1)))
        np.testing.assert_allclose(pts[0], pts[-1])
        x, y = pts.T
        twice = (x[:-1] * y[1:] - y[:-1] * x[1:]).sum()
        assert twice / (n * np.sin(2 * np.pi / n)) == pytest.approx(score)


@pytest.mark.parametrize("invalid", [[], [[]], [[.2, .8]], [[np.nan, 0, 1]], [[1.1, 0, .5]],
                                     [[-.1, 1, 1]], [["a", "b", "c"]]])
def test_invalid_accuracy(invalid):
    with pytest.raises(ValueError):
        compute_radar_coverage(invalid)


def test_indicators_keep_client_scores_separate():
    losses = np.array([[.1, .9], [.8, .2]])
    prefs = np.array([[.7, .3], [.3, .7]])
    baseline = compute_indicators(losses, prefs, ref_point=[1., 1.])
    assert "radar_coverage" not in baseline
    report = compute_indicators(losses, prefs, ref_point=[1., 1.],
                                client_accuracies=np.full((2, 5), .4))
    assert report.pop("radar_coverage") == pytest.approx(.16)
    assert baseline == pytest.approx(report)
    with pytest.raises(ValueError, match="one client"):
        compute_indicators(losses, prefs, ref_point=[1., 1.], client_accuracies=[[1, 1, 1]])


def test_profiles_end_to_end(tmp_path):
    generate = runpy.run_path(str(ROOT / "examples/federated_profiles.py"))
    draw = runpy.run_path(str(ROOT / "examples/plot_federated_profiles.py"))
    for tasks in (2, 3, 40):
        weights = np.array(generate["preferences"](tasks))
        np.testing.assert_allclose(weights.sum(1), np.ones(5))
    with pytest.raises(ValueError, match="two or more"):
        generate["holdout"]([np.arange(1)])
    p = get_problem("FMOL-MULTIMNIST", clients=4, partition="iid")
    data = ImageTasks(torch.randint(256, (48, *p.shape)), torch.randint(10, (48, 2)))
    train, valid = generate["holdout"](p.partition(data.targets))
    np.testing.assert_array_equal(np.sort(np.concatenate(train + valid)), np.arange(48))
    for i in range(1, 6):
        record = generate["run"](p, data, i, 1, 1, "step")
        (tmp_path / f"{p.problem_name}-s{i}.json").write_text(json.dumps(record))
    runs = draw["load_profiles"](tmp_path, p.problem_name)
    fig = draw["profile_figure"](runs)
    scores = np.array([r["accuracy"] for r in runs]).mean(2)
    assert f"{compute_radar_coverage(scores):.2%}" in [text.get_text() for text in fig.texts]
    plt.close(fig)
    plt.close(draw["profile_figure"](runs, task=2, order="winner"))
    with pytest.raises(ValueError, match="order"):
        client_radar(scores, ["x"] * 5, order="random")
    with pytest.raises(ValueError, match="label"):
        client_radar(scores, ["x"])
    with pytest.raises(ValueError, match="radius limit"):
        client_radar(scores, ["x"] * 5, radius_limit=.001)
    record["seed"] = 3
    (tmp_path / f"{p.problem_name}-s5.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="matching"):
        draw["load_profiles"](tmp_path, p.problem_name)


def test_celeba_radar_with_synthetic_scores(tmp_path):
    generate = runpy.run_path(str(ROOT / "examples/federated_profiles.py"))
    draw = runpy.run_path(str(ROOT / "examples/plot_federated_profiles.py"))
    for i, pref in enumerate(generate["preferences"](40), 1):
        profile = dict(problem="FMOL-CELEBA", solution=i, preference=pref, clients=10,
                       method="step", seed=0, partition="dirichlet", alpha=1.,
                       rounds=1, local_steps=1, batch_size=16, held_out=[2] * 10,
                       accuracy=[[.5] * 40] * 10)
        (tmp_path / f"FMOL-CELEBA-s{i}.json").write_text(json.dumps(profile))
    runs = draw["load_profiles"](tmp_path, "FMOL-CELEBA")
    fig = draw["profile_figure"](runs, task=40)
    assert "25.00%" in [text.get_text() for text in fig.texts]
    plt.close(fig)
    with pytest.raises(ValueError, match="Task indices"):
        draw["profile_figure"](runs, task=41)


@pytest.mark.parametrize("problem, rounds, expected, limit", [
    ("FMOL-MULTIMNIST", 150, "36.88%", 1.),
    ("FMOL-2MNIST-FMNIST", 50, "8.36%", 1.),
    ("FMOL-CIFAR100", 20, "0.28%", .15),
])
def test_recorded_radar(problem, rounds, expected, limit):
    draw = runpy.run_path(str(ROOT / "examples/plot_federated_profiles.py"))
    runs = draw["load_profiles"](ROOT / "results/federated/profiles", problem)
    assert runs[0]["rounds"] == rounds and runs[0]["clients"] == 100
    scores = np.array([r["accuracy"] for r in runs]).mean(axis=2)
    assert f"{compute_radar_coverage(scores):.2%}" == expected
    fig = draw["profile_figure"](runs, radius_limit=limit)
    labels = [text.get_text() for text in fig.texts]
    assert expected in labels
    if problem == "FMOL-2MNIST-FMNIST":
        assert "S4    0.45 / 0.45 / 0.1" in labels
    plt.close(fig)
