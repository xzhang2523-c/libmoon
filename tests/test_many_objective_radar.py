"""Verify the paired Multi-MNIST radar comparison."""

import json
from pathlib import Path
import runpy

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from torch.nn.utils import parameters_to_vector

from libmoon.metrics import compute_radar_coverage
from libmoon.problem.federated_data import ImageTasks
from libmoon.solver.gradient import MosTCore
from libmoon.util import get_problem


ROOT = Path(__file__).resolve().parents[1]


def test_active_client_gradients_match_full_most(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    demo = runpy.run_path(str(ROOT / "examples/many_objective_radar.py"))
    rng = torch.Generator().manual_seed(9)
    images = torch.rand(6, 2, 1, 28, 28, generator=rng)
    targets = torch.randint(10, (6, 2, 2), generator=rng)
    models = [get_problem("FMOL-MULTIMNIST", seed=i).build_model() for i in (0, 1)]
    losses = torch.stack([demo["client_losses"](m, images, targets) for m in models])
    jacobian = torch.stack([torch.stack([
        parameters_to_vector(torch.autograd.grad(value, tuple(m.parameters()), retain_graph=True))
        for value in row]) for row, m in zip(losses, models)])
    inputs = torch.stack([parameters_to_vector(m.parameters()) for m in models])
    expected = MosTCore(n_aux=0).get_gradient(jacobian, inputs, losses)
    demo["most_step"](models, images, targets)
    actual = torch.stack([parameters_to_vector([p.grad for p in m.parameters()]) for m in models])
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-4)


def test_two_training_loops(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    demo = runpy.run_path(str(ROOT / "examples/many_objective_radar.py"))
    p = get_problem("FMOL-MULTIMNIST", partition="iid", clients=4)
    rng = torch.Generator().manual_seed(42)
    data = ImageTasks(torch.randint(256, (40, *p.shape), generator=rng),
                      torch.randint(10, (40, 2), generator=rng))
    for method in ["MosT", "STCH-Set"]:
        result = demo["run"](p, data, method, 0, count=2, steps=2, batch_size=2)
        assert result["held_out"] == [2] * 4
        scores = np.array(result["accuracy"]).mean(axis=2)
        assert result["coverage"] == pytest.approx(compute_radar_coverage(scores))


def test_archived_client_radars(tmp_path):
    plot = runpy.run_path(str(ROOT / "examples/plot_many_objective_radar.py"))
    folder = ROOT / "results/many-objective/radar"
    results = plot["load_results"](folder)
    assert len(results) == 10
    for record in results.values():
        assert record["steps"] == 150 and sum(record["held_out"]) == 11955
    fig = plot["comparison_figure"](results)
    assert len(fig.axes) == 2
    assert {"64.09%", "64.75%"} <= {t.get_text() for t in fig.texts}
    plt.close(fig)
    for method in plot["METHODS"]:
        name = f"{method}-0.json"
        record = json.loads((folder / name).read_text(encoding="utf8"))
        if method == "STCH-Set":
            record["split_seed"] += 1
        (tmp_path / name).write_text(json.dumps(record), encoding="utf8")
    with pytest.raises(ValueError, match="matching partitions"):
        plot["load_results"](tmp_path, [0])
