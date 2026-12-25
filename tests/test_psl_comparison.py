"""Run with python -m pytest tests/test_psl_comparison.py. No downloads or dataset required."""

import csv
import math
import unittest

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from scripts.psl_comparison.train import (
    IMAGE,
    METHODS,
    SYNTHETIC,
    HyperNet,
    LowRank,
    classification,
    hypervolume,
    predictions,
    run,
    vlmop1,
)


class Tests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(39)

    def test_hv(self):
        mixed = [[1, 0.5], [0.5, 1], [0.5, 1], [0.2, 0.2], [-0.1, 1]]
        self.assertAlmostEqual(hypervolume(mixed), 0.75)
        self.assertAlmostEqual(hypervolume(1 - np.array(mixed), True), 0.75)
        with self.assertRaises(ValueError):
            hypervolume([[0.5, float("nan")]])

    def test_vlmop1_front_and_weighted_gap(self):
        a = torch.linspace(0, 1, 11, dtype=torch.float64)
        x_star = ((2 * a[:, None] - 1) / math.sqrt(10)).expand(-1, 10)
        exact = torch.stack([(1 - a) ** 2, a**2], 1)
        torch.testing.assert_close(vlmop1(x_star), exact)
        x = torch.rand_like(x_star) * 2 - 1
        gap = ((vlmop1(x) - exact) * torch.stack([a, 1 - a], 1)).sum(1)
        torch.testing.assert_close(gap, (x - x_star).square().sum(1) / 4)

    def test_low_rank_and_freeze(self):
        model = LowRank(IMAGE, 4)
        with torch.no_grad():
            for b in model.b:
                b.normal_(0, 0.02)
        model.freeze()
        alpha = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.3, 0.7]])
        layers, reg = model(alpha)
        expected = []
        for n, (weight, bias) in enumerate(layers):
            torch.testing.assert_close(weight[2], 0.3 * weight[0] + 0.7 * weight[1])
            delta = torch.bmm(model.b[n], model.a[n])
            torch.testing.assert_close(weight[:2], model.base[n].weight[None] + 4 * delta)
            self.assertLessEqual(int(torch.linalg.matrix_rank(delta[0]).item()), 8)
            expected.append(
                2 * F.cosine_similarity(delta[0].flatten(), delta[1].flatten(), dim=0) ** 2
            )
        torch.testing.assert_close(reg, torch.stack(expected).mean())
        (reg + layers[0][0].mean()).backward()
        self.assertTrue(all(p.grad is None for p in model.base.parameters()))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in [*model.a, *model.b]))

    def test_grouped_lenet(self):
        x = torch.rand(7, 1, 28, 28)
        a = torch.tensor([[0.3, 0.7], [1.0, 0.0], [0.1, 0.9], [0.0, 1.0]])
        for model in (HyperNet(IMAGE), LowRank(IMAGE, 2)):
            layers, _ = model(a)
            logits = predictions(x, layers)
            for i in range(len(a)):

                def fc(h, j):
                    return F.linear(h, layers[j][0][i], layers[j][1][i])

                h = x
                for w, b in layers[:2]:
                    h = F.conv2d(h, w[i].reshape(w.shape[1], -1, 5, 5), b[i])
                    h = F.relu(F.max_pool2d(h, 2))
                h = F.relu(fc(h.flatten(1), 2))
                for k in (0, 1):
                    out = fc(F.relu(fc(h, 3 + 2 * k)), 4 + 2 * k)
                    torch.testing.assert_close(out, logits[i, :, k], atol=1e-6, rtol=1e-4)

    def test_head_order(self):
        y = torch.tensor([[2, 1], [3, 0]])
        pred = F.one_hot(y, num_classes=10).float()[None] * 10.0
        pred[:, :, 1] = pred[:, :, 1].roll(1, -1)
        ce = classification(pred, y)
        self.assertLess(ce[0, 0].item(), 0.001)
        self.assertGreater(ce[0, 1].item(), 9.0)

    def test_training(self):
        data = (torch.rand(16, 1, 28, 28), torch.randint(0, 10, (16, 2)))
        for task, inputs in (("mnist", (data, data)), ("fashion", (data, data)), ("vlmop1", None)):
            for method in METHODS:
                d = run(task, method, 0, torch.device("cpu"), inputs, smoke=True)
                self.assertEqual(len(d["standard"]["losses"]), 11)
                self.assertEqual(len(d["mapping"]["losses"]), 20)
                self.assertEqual(len(d["history"]), 0 if inputs is None else 2)
                self.assertTrue(math.isfinite(d["standard"]["hv"]))
                self.assertEqual(d["final_trainable"] < d["params"], method == "LORPMAN")
        self.assertEqual(sum(p.numel() for p in HyperNet(IMAGE).parameters()), 2792950)
        self.assertEqual(sum(p.numel() for p in LowRank(SYNTHETIC, 2).parameters()), 24)


def test_vlmop1_matches_library():
    from libmoon.problem.synthetic.vlmop import VLMOP1

    x = torch.linspace(-1, 1, 60).reshape(6, 10)
    torch.testing.assert_close(vlmop1(x), VLMOP1(n_var=10).evaluate(x))


def test_final_recipes_and_grid():
    from scripts.psl_comparison.train import RECIPES, SEEDS, preferences, schedule

    assert SEEDS == tuple(range(6))
    assert len(RECIPES) == 6
    assert (RECIPES["mnist", "PHN"].epochs, RECIPES["mnist", "PHN"].lr) == (22, 0.001)
    assert (RECIPES["fashion", "PHN"].epochs, RECIPES["fashion", "PHN"].lr) == (20, 0.0008)
    for task in ("mnist", "fashion"):
        config = RECIPES[task, "LORPMAN"]
        assert (config.epochs, config.freeze, config.scale, config.orth) == (22, 20, 4, 0.005)
        assert config.factor_lr * config.lr == pytest.approx(0.0024)
    cfg = RECIPES["vlmop1", "LORPMAN"]
    assert (cfg.freeze, cfg.scale, cfg.orth) == (8, 2, 0.0)
    for synthetic, end in [(True, 0.08), (False, 0.012)]:
        w = preferences(100, torch.Generator().manual_seed(24), synthetic)
        torch.testing.assert_close(w.sum(-1), torch.ones(100, 4))
        assert torch.all(torch.diff(w[:, :, 0]) > 0)
        if not synthetic:
            assert torch.all(w[:, 0, 0] <= 0.1625)
            assert torch.all(w[:, -1, 0] >= 0.8375)
        assert schedule(1.0, synthetic) == pytest.approx(end)
    assert schedule(0.04, False) == 1.0


def test_order_term_penalizes_inverted_preference():
    from scripts.psl_comparison.train import order_loss

    a = torch.tensor([[0.1, 0.9], [0.5, 0.5], [0.9, 0.1]])
    pairs = torch.triu_indices(3, 3, 1)
    assert order_loss(1 - a, a, pairs, 0.03).item() == pytest.approx(0.0, abs=1e-7)
    y = a.clone().requires_grad_()
    penalty = order_loss(y, a, pairs, 0.03)
    assert penalty.item() > 0
    penalty.backward()
    assert y.grad[-1, 0] > 0 and y.grad[0, 0] < 0


def test_mapping_keeps_preference_pairs(tmp_path):
    from scripts.psl_comparison.audit import save
    from scripts.psl_comparison.report import DATA, read_mapping

    with (DATA / "mapping.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 720
    path = tmp_path / "mapping.csv"
    save(path, rows[::-1])
    panels = read_mapping(path)
    for (task, method), (w, y, avg, cov, sd) in panels.items():
        assert w.shape == (20, 2) and y.shape == (6, 20, 2)
        np.testing.assert_allclose(avg, y.mean(0))
        np.testing.assert_allclose(sd, y.std(0, ddof=1))
        for i in range(20):
            np.testing.assert_allclose(cov[i], np.cov(y[:, i].T), atol=1.0e-14)
    save(path, rows + [rows[0]])
    with pytest.raises(ValueError, match="duplicate"):
        read_mapping(path)
    save(path, [r for r in rows if r["seed"] != "5"])
    with pytest.raises(ValueError, match="Missing record"):
        read_mapping(path)
    rows[0]["alpha1"] = 0.25
    save(path, rows)
    with pytest.raises(ValueError, match="preference grid"):
        read_mapping(path)


def test_table_scores_each_seed_before_averaging(tmp_path):
    from scripts.psl_comparison.audit import save
    from scripts.psl_comparison.report import TASKS, table
    from scripts.psl_comparison.train import SEEDS

    pts, seeds, summary = [], [], []
    side = np.arange(1.0, 7.0) / 8
    mean = (side**2).mean()
    sd = (side**2).std(ddof=1)
    assert mean != side.mean() ** 2
    for t in TASKS:
        for m in METHODS:
            for s in SEEDS:
                x = side[s]
                for i in range(11):
                    pts.append(
                        dict(
                            task=t,
                            method=m,
                            seed=s,
                            index=i,
                            alpha1=i / 10,
                            alpha2=1 - i / 10,
                            accuracy1=x,
                            accuracy2=x,
                            L1=1 - x,
                            L2=1 - x,
                        )
                    )
                seeds.append(dict(task=t, method=m, seed=s, hv=x * x))
            summary.append(dict(task=t, method=m, n=6, mean_hv=mean, sd_hv=sd))
    for fname, rows in [("points", pts), ("by-seed", seeds), ("summary", summary)]:
        save(tmp_path / (fname + ".csv"), rows)
    assert table(tmp_path).count(f"{mean:.5f} ± {sd:.5f}") == 6
    summary[0]["sd_hv"] = (side**2).std(ddof=0)
    save(tmp_path / "summary.csv", summary)
    with pytest.raises(AssertionError):
        table(tmp_path)


def test_published_six_seed_report(tmp_path):
    from scripts.psl_comparison.report import DATA, read_training, render
    from scripts.psl_comparison.train import RECIPES

    render(DATA, tmp_path)
    md = (DATA.parent / "README.md").read_text(encoding="utf8")
    for tab in (tmp_path / "table.md").read_text(encoding="utf8").strip().split("\n\n"):
        assert tab in md
    for name in ("mapping", "objectives", "loss-bands", "convergence"):
        for ext in ("png", "pdf"):
            path = f"figures/{name}.{ext}"
            assert path in md
            assert (DATA.parent / path).is_file()
            assert (tmp_path / f"{name}.{ext}").stat().st_size > 1000
    html = (tmp_path / "explore.html").read_text(encoding="utf8")
    assert "__PAYLOAD__" not in html and 'id="weight"' in html
    assert "baseline" not in html and 'id="continued"' not in html
    traces = read_training(DATA / "training.csv")
    assert len(traces) == 4
    for k, z in traces.items():
        assert z.shape == (6, RECIPES[k].epochs)


def test_missing_or_extra_probe(tmp_path):
    from scripts.psl_comparison.audit import save
    from scripts.psl_comparison.report import DATA, read_training

    with (DATA / "training.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    path = tmp_path / "training.csv"
    save(path, rows[:-1])
    with pytest.raises(ValueError, match="Missing record"):
        read_training(path)
    save(path, rows + [dict(rows[0], seed=17)])
    with pytest.raises(ValueError, match="Unexpected training"):
        read_training(path)
