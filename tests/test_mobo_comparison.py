"""Check the Figure 7 budget, selections, derivatives and released measurements."""

import csv
from pathlib import Path

import numpy as np
import pytest
import torch

from libmoon.metrics import compute_hv
from libmoon.solver.mobo.methods.numerics import directional_ei_gradient
from libmoon.solver.mobo.utils.lhs import lhs
from libmoon.util.problems import get_problem
from scripts.mobo_comparison.protocol import (
    ALL_METHODS,
    BUDGET,
    METHODS,
    PAPER_REF,
    PROBLEMS,
    SEEDS,
    checkpoints,
)
from scripts.mobo_comparison.report import area, collect, initial_design, summarize


def test_paper_budget_and_paired_lhs():
    state = np.random.get_state()
    for name, dim in PROBLEMS.items():
        problem = get_problem(name, n_var=dim)
        fe = checkpoints(name)
        assert fe[0] == (43 if name == "RE21" else 87)
        assert fe[-1] == 200 and fe[-1] - fe[-2] == (2 if name == "RE21" else 3)
        assert (np.diff(fe[:-1]) == 5).all()
        design = initial_design(problem, 0)
        unit = (design - problem.lbound) / (problem.ubound - problem.lbound)
        for column in unit.T:
            np.testing.assert_array_equal(np.sort((column * fe[0]).astype(int)), np.arange(fe[0]))
        assert not np.array_equal(design, initial_design(problem, 1))
    np.testing.assert_array_equal(np.random.get_state()[1], state[1])


def test_hv_sweep_dominated_duplicates_and_outside_points():
    points = np.array([[0.2, 0.8], [0.6, 0.3], [0.6, 0.3], [0.7, 0.5], [1.1, -0.1]])
    assert area(points, (1, 1)) == pytest.approx(0.36)
    assert area(points, (0, 0)) == 0.0
    for ref in [(1, 1), PAPER_REF]:
        for end in range(1, len(points) + 1):
            assert area(points[:end], ref) == pytest.approx(compute_hv(points[:end], ref_point=ref))


def test_missing_cells_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="Expected one run"):
        collect([tmp_path])


def test_greedy_selection_matches_exhaustive_hv():
    pytest.importorskip("botorch")
    from scripts.mobo_comparison.greedy import greedy_indices

    rng = np.random.default_rng(42)
    for _ in range(8):
        front = rng.normal(size=(8, 2))
        candidates = rng.normal(size=(16, 2))
        ref = np.vstack((front, candidates)).max(axis=0)
        selected = greedy_indices(front, candidates, 5)
        assert len(set(selected)) == 5
        for i, pick in enumerate(selected):
            bank = np.vstack((front, candidates[selected[:i]]))
            scores = [compute_hv(np.vstack((bank, c)), ref_point=ref) for c in candidates]
            assert scores[pick] == pytest.approx(max(scores), abs=1e-12)
    assert greedy_indices(np.zeros((1, 2)), np.ones((4, 2)), 3) == [0, 1, 2]


def test_upstream_and_product_updates_have_distinct_derivatives():
    pytest.importorskip("botorch")
    from scripts.mobo_comparison.historical import upstream_gradient

    x = torch.tensor([[0.1, 0.5]], dtype=torch.double, requires_grad=True)
    mean, std = x * 1.7, x * 0.2 + 0.3
    ref = torch.ones_like(mean)
    z = (ref - mean) / std
    dist = torch.distributions.Normal(0.0, 1.0)
    ei = (ref - mean) * dist.cdf(z) + std * dist.log_prob(z).exp()
    jac = torch.eye(2, dtype=x.dtype)[None]
    args = mean, std, ref, 1.7 * jac, 0.2 * jac
    own = torch.autograd.grad(ei.square().sum() / 2, x, retain_graph=True)[0]
    product = torch.autograd.grad(ei.prod(), x)[0]
    torch.testing.assert_close(upstream_gradient(*args), own)
    torch.testing.assert_close(directional_ei_gradient(*args), product)
    assert not torch.allclose(own, product)


@pytest.mark.integration
@pytest.mark.parametrize("method", ALL_METHODS)
def test_real_solver_with_partial_last_batch(method):
    pytest.importorskip("botorch")
    from scripts.mobo_comparison.run import solver_class

    np.random.seed(2)
    torch.manual_seed(2)
    problem = get_problem("ZDT1", n_var=3)
    x = lhs(3, samples=7)
    options = (
        dict(n_partitions=5, moead_iterations=2)
        if method == METHODS[0]
        else dict(n_steps=3, n_pref_update=4, n_candidate=8)
    )
    result = solver_class(method)(problem, x, 10, 2, ref_point=PAPER_REF, **options).solve()
    assert list(result["hv"]) == [7, 9, 10]
    assert result["hv"][10] == pytest.approx(area(result["y"], PAPER_REF))


def test_released_observations_and_seed_statistics():
    data = Path(__file__).resolve().parents[1] / "results" / "mobo" / "data"
    with np.load(data / "runs.npz", allow_pickle=False) as arrays:
        summary, rows, diagnostics = summarize(arrays)
    assert len(diagnostics) == len(ALL_METHODS) * len(PROBLEMS) * len(SEEDS)
    assert len(summary) == 2 * len(ALL_METHODS) * len(PROBLEMS)
    for file, expected in [("curves", rows), ("final", [r for r in rows if r["fe"] == BUDGET])]:
        with (data / f"{file}.csv").open(encoding="utf-8") as f:
            records = list(csv.DictReader(f))
        assert len(records) == len(expected)
        for row, recomputed in zip(records, expected):
            for field, value in recomputed.items():
                if isinstance(value, str):
                    assert row[field] == value
                else:
                    assert float(row[field]) == pytest.approx(value, abs=1e-11)
