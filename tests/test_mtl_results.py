"""Check the reported metrics and both training paths without downloading any data."""

import json

import pytest
import torch
from torch.nn import functional as F

from libmoon.metrics.fairness import binary_fairness_report
from libmoon.solver.gradient.methods.core.pcgrad_core import PCGradCore
from scripts.mtl_results import IMAGE_METHODS, TABLE_METHODS
from scripts.mtl_results.report import ROOT, fair_scores, image_scores, read_results, render, summarize
from scripts.mtl_results.run import checked_source, image_counts, probability_gap, tabular_backward, train_images


def test_both_requires_two_correct_answers_on_the_same_image():
    labels = torch.tensor([[0, 1], [2, 3], [5, 4], [6, 7]])
    pred = torch.tensor([[0, 1], [2, 4], [9, 4], [1, 0]])
    counts = image_counts(pred, labels)
    assert counts == {"left": 2, "right": 2, "both": 1}
    assert image_scores({"correct": counts}, 4) == [50., 50., 50., 25.]
    with pytest.raises(ValueError, match="joint"):
        image_scores({"correct": {**counts, "both": 0}}, 3)


def test_offline_gaps_match_library_in_percentage_points():
    labels = torch.tensor([1, 0, 1, 1, 0, 1, 0, 0, 1])
    groups = torch.tensor([0, 0, 1, 0, 1, 1, 0, 1, 0])
    logits = torch.tensor([-1., 0., 0., 1., 1., -1., -1., 1., 2.])
    ref = binary_fairness_report(logits, labels, groups)
    counts = {g: {k: row[k] for k in ("tp", "fp", "tn", "fn")} for g, row in ref["groups"].items()}
    metrics = ["accuracy", "demographic_parity_difference", "true_positive_rate_difference",
               "false_positive_rate_difference", "equalized_odds_difference"]
    assert fair_scores(dict(groups=counts, bce=.4), len(labels)) == pytest.approx(
        [100 * ref[k] for k in metrics] + [.4])
    counts["0"].update(tp=0, fn=0)
    with pytest.raises(ValueError, match="Undefined"):
        fair_scores(dict(groups=counts, bce=.4), len(labels))


def test_training_gap_uses_group_means():
    logits = torch.logit(torch.tensor([.3, .7, .8]))
    assert probability_gap(logits, torch.tensor([0, 0, 1])).item() == pytest.approx(.3)
    assert probability_gap(logits, torch.ones(3)).item() == 0


@pytest.mark.parametrize("method", TABLE_METHODS)
def test_tabular_gradient_routing(method):
    # Orthogonal gradients with unequal lengths make the MGDA solution unique.
    model = torch.nn.Linear(2, 1, bias=False)
    a, b = model.weight[0]
    tabular_backward(model, method, a, 2 * b, PCGradCore(0))
    expected = {"bce": [1., 0.], "dp_0.25": [1., .5], "dp_1": [1., 2.],
                "mgda": [.8, .4], "pcgrad": [1., 2.]}
    torch.testing.assert_close(model.weight.grad[0], torch.tensor(expected[method]))
    model.zero_grad()
    prediction = model(torch.ones((2, 2))).ravel()
    bce = F.binary_cross_entropy_with_logits(prediction, torch.ones(2))
    tabular_backward(model, method, bce, probability_gap(prediction, torch.zeros(2)), PCGradCore(0))
    assert torch.isfinite(model.weight.grad).all() and model.weight.grad.norm() > 0


@pytest.mark.parametrize("method", IMAGE_METHODS)
def test_image_training_and_evaluation(method, tmp_path):
    import numpy as np
    from libmoon.problem.mtl.loaders.multimnist_loader import MultiMNISTData

    rng = np.random.default_rng(17)
    path = tmp_path / "pairs.npz"
    np.savez(path, trainX=rng.random((7, 36, 36)), trainLabel=rng.integers(10, size=(7, 2)),
             testX=rng.random((3, 36, 36)), testLabel=rng.integers(10, size=(3, 2)))
    train, test = [MultiMNISTData("mnist", split, root=path, val_size=0) for split in ("train", "test")]
    result = train_images(method, 0, train, test, 1)
    assert result["updates"] == 1
    assert all(0 <= v <= 100 for v in image_scores(result, 3))


def test_refuse_unrecognized_author_file_before_deserialization(tmp_path):
    (tmp_path / "multi_mnist.pickle").write_bytes(b"wrong file")
    with pytest.raises(ValueError, match="SHA-256"):
        checked_source(tmp_path, "mnist")


def test_results_index_and_mtl_report_paths():
    from scripts.verify_results import RESULTS

    assert ROOT == RESULTS
    index = (ROOT.parent / "README.md").read_text(encoding="utf-8")
    assert "](mtl/)" in index and "](mtl/#reproduction)" in index
    assert "#other-experiments" not in index
    report = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in ("CPU_BASELINES.md", "cifar100.json", "groups.json", "seeds.json",
                 "source_hashes.json", "value_only.json"):
        assert (ROOT / name).is_file()
        assert f"]({name})" not in report
    assert "](CPU_BASELINES.md#reproduce-the-experiments)" in report


def test_archived_tables_and_paired_seeds():
    summary = read_results(ROOT)
    text = (ROOT / "CPU_BASELINES.md").read_text(encoding="utf-8")
    assert render(text, summary) == text
    data = json.loads((ROOT / "credit.json").read_text(encoding="utf-8"))
    data["runs"][0] = data["runs"][-1]
    with pytest.raises(ValueError, match="duplicate"):
        summarize(data)


def test_four_device_partition_and_merge(tmp_path):
    from scripts.mtl_results.four_gpu import assignments, merge

    plan = assignments()
    assert sorted(map(len, plan)) == [4, 4, 5, 5]
    originals = {}
    for task in ("mnist", "fashion"):
        original = json.loads((ROOT / f"{task}.json").read_text(encoding="utf-8"))
        originals[task] = original
        for rank, jobs in enumerate(plan):
            subset = [(s, m) for t, s, m in jobs if t == task]
            if not subset:
                continue
            rows = {(r["seed"], r["method"]): r for r in original["runs"]}
            split = dict(original, runs=[rows[pair] for pair in subset])
            path = tmp_path / str(rank) / f"{task}.json"
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(split), encoding="utf-8")
    merge(tmp_path)
    for task, expected in originals.items():
        assert json.loads((tmp_path / f"{task}.json").read_text(encoding="utf-8")) == expected


def test_mtl_report_contains_only_five_tasks_and_reproduction():
    from scripts.mtl_results.paper import render_mtl

    section = render_mtl()
    assert (ROOT / "README.md").read_text(encoding="utf-8") == section
    assert section.count("test losses L1 and L2") == 5
    for task in ("adult", "credit", "compas", "mnist", "fashion"):
        for ext in ("json", "png"):
            path = f"losses/{task}.{ext}"
            assert f"]({path})" in section and (ROOT / path).is_file()
    assert "## Reproduction" in section
    for removed in ("Separate CPU baselines", "Other experiments", "Hypervolume by task",
                    "GPI-LS interactions", "Grouped CIFAR-100", "#other-experiments"):
        assert removed not in section


def test_loss_axes_use_test_bce_and_total_sample_deo():
    from libmoon.problem.mtl.objectives import DEOHyperbolicTangentRelaxation
    from scripts.mtl_results.loss_train import objectives

    z = torch.tensor([[-2., 1., 4., 0., -1.], [1., -2., -3., 1., 2.]], requires_grad=True)
    y = torch.tensor([1, 1, 1, 0, 0])
    a = torch.tensor([0, 1, 1, 0, 1])
    actual = objectives({"logits": z.unsqueeze(-1)}, y, a)
    t = z.sigmoid().tanh()
    torch.testing.assert_close(actual[:, 1], (t[:, 0] - t[:, 1] - t[:, 2]).abs() / 5)
    ref = DEOHyperbolicTangentRelaxation()
    for row, (bce, deo) in zip(z, actual, strict=True):
        torch.testing.assert_close(bce, F.binary_cross_entropy_with_logits(row, y.float()))
        torch.testing.assert_close(deo, ref(row, labels=y, sensible_attribute=a))
    assert torch.isfinite(torch.autograd.grad(actual.sum(), z)[0]).all()


def test_deo_difference_precedes_absolute_value_across_batches():
    from scripts.mtl_results.loss_train import evaluate

    def forward(params, x):
        return {"logits": x.unsqueeze(0)}

    # Two batches have opposite signed differences on identical probabilities.
    group = torch.arange(1024) // 512
    points = evaluate({}, forward, (torch.ones(1024, 1), torch.ones_like(group), group))
    assert points[0][1] == pytest.approx(0.)


def test_image_axes_match_table_two_bottom_right_then_upper_left():
    from scripts.mtl_results.loss_train import objectives

    y = torch.tensor([[0, 1], [1, 2]])
    left = torch.tensor([[[4., 1., 0.], [2., 3., 0.]]])
    right = left.flip(1)
    actual = objectives({"logits_l": left, "logits_r": right}, y)
    torch.testing.assert_close(actual[0, 0], F.cross_entropy(right[0], y[:, 1]))
    torch.testing.assert_close(actual[0, 1], F.cross_entropy(left[0], y[:, 0]))
    assert actual[0, 0] > actual[0, 1]


def test_batched_directions_match_reference_solvers():
    from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda
    from libmoon.solver.gradient.methods.moosvgd_solver import get_svgd_gradient
    from libmoon.solver.gradient.methods.pmtl_solver import get_d_paretomtl, get_d_paretomtl_init
    from scripts.mtl_results.loss_directions import direction
    from scripts.vlmop2_psl.directions import epo

    j = torch.randn((3, 2, 7), generator=torch.Generator().manual_seed(7), dtype=torch.double)
    rays = torch.tensor([[.8, .2], [.5, .5], [.2, .8]], dtype=j.dtype)
    losses = torch.tensor([[.36, .37], [.37, .38], [.35, .39]], dtype=j.dtype)
    shared = j[:, :, :5]
    alphas = {"mgda": torch.stack([solve_mgda(row) for row in shared]),
              "epo": epo(shared, losses, rays)[0]}
    for method, alpha in alphas.items():
        actual = direction(method, j, losses, rays, 5, False)
        torch.testing.assert_close(actual, (alpha.unsqueeze(-1) * j).sum(1))
    for warmup in (True, False):
        actual = direction("pmtl", j, losses, rays, 5, warmup)
        for i, row in enumerate(shared):
            args = row.numpy(), losses[i].numpy(), rays.numpy(), i
            expected = get_d_paretomtl_init(*args)[0] if warmup else get_d_paretomtl(*args)
            torch.testing.assert_close(actual[i], torch.as_tensor(expected) @ j[i], atol=1e-5, rtol=1e-5)
    actual = direction("svgd", j, losses.clone(), rays, 5, False)
    torch.testing.assert_close(actual, get_svgd_gradient(j, j[:, 0], losses))


def test_loss_figures_only_show_original_pairs_and_preference_rays(tmp_path):
    import numpy as np
    from matplotlib import pyplot as plt

    from libmoon.util.mtl import get_mtl_prefs
    from scripts.mtl_results.figures import panels
    from scripts.mtl_results.loss_protocol import FRONTS, K, SOLVERS, TASKS, read_front

    report = (ROOT / "README.md").read_text(encoding="utf-8")
    assert report.count("![") == len(TASKS)
    for task in TASKS:
        assert f"](losses/{task}.png)" in report
        assert f"](losses/{task}.json)" in report
        record = read_front(FRONTS, task)
        expected = get_mtl_prefs("compass" if task == "compas" else task, K)
        np.testing.assert_allclose(record["rays"], expected.numpy())
        fig = panels(record)
        try:
            assert len(fig.axes) == len(SOLVERS) == 10
            for i, (ax, (method, label)) in enumerate(zip(fig.axes, SOLVERS.items(), strict=True)):
                assert ax.get_xlabel() == "$L_1$" and ax.get_ylabel() == "$L_2$"
                assert ax.texts[0].get_text() == f"({chr(97+i)}) {label}"
                assert len(ax.collections) == 1 and len(ax.lines) == K
                points = ax.collections[0].get_offsets()
                np.testing.assert_array_equal(points, record["losses"][method])
                assert all(ax.viewLim.contains(x, y) for x, y in points)
                for line, (a, b) in zip(ax.lines, record["rays"], strict=True):
                    assert line.is_dashed()
                    (u, v), (x, y) = line.get_xydata()
                    assert u == v == 0 and x > 0 and y / x == pytest.approx(b / a)
        finally:
            plt.close(fig)

    record["losses"]["ls"].pop()
    (tmp_path / f"{task}.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid ls"):
        read_front(tmp_path, task)


@pytest.mark.parametrize("tol,sigma", [(0.01, 0.95), (0.01, 0.5), (0.003, 0.95), (0.003, 0.5)])
def test_mtl_pmgda_matches_core_on_both_sides_of_band(tol, sigma):
    from libmoon.solver.gradient.methods.pmgda_solver import PMGDACore
    from scripts.mtl_results.loss_directions import direction

    rays = torch.tensor([[.8, .2], [.5, .5], [.2, .8]], dtype=torch.double)
    # Distances near 0.001, 0.007 and 0.25 exercise both branches of the solver.
    losses = torch.tensor([[.4, .101], [.41, .4], [.36, .39]], dtype=torch.double)
    j = torch.randn((3, 2, 9), generator=torch.Generator().manual_seed(9), dtype=torch.double)
    core = PMGDACore(6, rays, h_tol=tol, sigma=sigma)
    alpha = torch.stack([core.get_alpha(g[:, :6], f, i) for i, (g, f) in enumerate(zip(j, losses))])
    assert core.diagnostics["prediction_steps"] == (2 if tol == .01 else 1)
    assert core.diagnostics["lp_calls"] >= 1
    actual = direction("pmgda", j, losses, rays, 6, False, pmgda_params=(tol, sigma))
    torch.testing.assert_close(actual, (alpha.unsqueeze(-1) * j).sum(1), rtol=2e-6, atol=2e-8)


def test_pmgda_validation_selection_and_ties():
    from scripts.mtl_results.loss_protocol import K, PMGDA_GRID, select_pmgda, validation_hv

    pairs = [[.3, .2], [.5, .1], [.5, .3], [1.1, .05]] + [[.3, .2]] * (K - 4)
    assert validation_hv("adult", pairs) == pytest.approx(.61)
    trials = [dict(h_tol=h, sigma=s, validation_losses=pairs, hv=.61) for h, s in PMGDA_GRID]
    assert select_pmgda("adult", trials) == {"h_tol": .01, "sigma": .95}
    trials[1].update(validation_losses=[[.2, .1]] * K, hv=.72)
    assert select_pmgda("adult", trials) == {"h_tol": .01, "sigma": .5}
    trials[1]["hv"] = .99
    with pytest.raises(ValueError, match="validation HV"):
        select_pmgda("adult", trials)


def test_pmgda_is_panel_a_and_archives_match_selection(tmp_path):
    from scripts.mtl_results.loss_protocol import FRONTS, SOLVERS, TASKS, read_front

    assert next(iter(SOLVERS.items())) == ("pmgda", "PMGDA")
    report = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "cosmos" not in report.lower()
    for task in TASKS:
        record = read_front(FRONTS, task)
        tuning = record["pmgda"]
        assert set(record["losses"]) == set(SOLVERS)
        assert len(tuning["trials"]) == 4
        assert (f"PMGDA** · h_tol = {tuning['selected']['h_tol']} · "
                f"σ = {tuning['selected']['sigma']}") in report
        tuning["selected"]["sigma"] = 0
        (tmp_path / f"{task}.json").write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(ValueError, match="PMGDA selection"):
            read_front(tmp_path, task)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_pmgda_exact_alignment_does_not_amplify_projection_roundoff(dtype):
    from libmoon.solver.gradient.methods.pmgda_solver import constraint, ray_components
    from scripts.mtl_results.loss_directions import direction

    aligned = torch.tensor([.27205, .27205], dtype=dtype)
    off = aligned.clone()
    off[1] = torch.nextafter(off[1], off.new_tensor(1.))
    f = torch.stack([aligned, off]).requires_grad_()
    p = torch.full_like(f, .5)
    _, h = ray_components(f, p)
    assert h[0] == 0 and h[1] > 0
    grad = torch.autograd.grad(h.sum(), f)[0]
    assert torch.equal(grad[0], torch.zeros_like(grad[0]))
    assert grad[1].norm() > 0
    assert constraint(f[0], p[0]).item() == 0.
    j = torch.eye(2, dtype=dtype).unsqueeze(0)
    result = direction("pmgda", j, f[:1].detach(), p[:1], 2, False, pmgda_params=(.01, .5))
    torch.testing.assert_close(result, p[:1])
