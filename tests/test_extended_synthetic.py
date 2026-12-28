"""Independent references and front checks for synthetic families.

moea_cases.json contains MOEA Framework 5.1 objective values (UF1–10 and
MaF2–13). Each class was evaluated on two physical input vectors using the
Java Problem.evaluate API with default dimensions and five MaF objectives.
No JVM or download is needed to replay the fixtures.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from pymoo.problems import get_problem as pymoo_problem

from libmoon.problem import ManyObjective
from libmoon.problem.synthetic import SCALABLE_PROBLEMS, SYNTHETIC_PROBLEMS
from libmoon.util import get_problem

CASES = json.loads((Path(__file__).parent / "fixtures" / "moea_cases.json").read_text())


def test_registry():
    counts = {"ZDT": 6, "VLMOP": 2, "DTLZ": 7, "MAF": 15, "WFG": 9, "UF": 10}
    assert set(SYNTHETIC_PROBLEMS) == {
        f"{prefix}{i}" for prefix, count in counts.items() for i in range(1, count + 1)
    }
    assert len(SCALABLE_PROBLEMS) == 31
    assert set(ManyObjective.families) == set(SCALABLE_PROBLEMS) | {
        "QUADRATIC_FUNC", "MIXED_LINEAR_REGRESSION", "MIXED_NONLINEAR_REGRESSION",
    }


@pytest.mark.parametrize("name", SYNTHETIC_PROBLEMS)
def test_synthetic_keeps_standard_objectives(name):
    problem = get_problem(name)
    scaled = get_problem(name.lower(), normalize=True)
    x = np.random.default_rng(46).uniform(problem.lbound, problem.ubound, (4, problem.n_var))
    if name == "ZDT5":
        x = x.round()
    y = problem(x)
    assert y.shape == (4, problem.n_obj)
    np.testing.assert_allclose(y, get_problem(name, normalize=False)(x))
    np.testing.assert_allclose(scaled(x), scaled.normalize_objectives(y))
    t = torch.tensor(x, requires_grad=name != "ZDT5")
    z = problem(t)
    np.testing.assert_allclose(z.detach(), y, atol=1e-9, rtol=1e-9)
    if t.requires_grad:
        assert torch.isfinite(torch.autograd.grad(z.sum(), t)[0]).all()
    front = scaled.get_pf(n_points=101)
    assert front.shape[1] == problem.n_obj and np.isfinite(front).all()
    assert np.all((front >= 0) & (front <= 1))
    raw_front = problem.get_pf(n_points=101)
    np.testing.assert_allclose(scaled.denormalize_objectives(front), raw_front, atol=1e-7)
    dominates = (raw_front[:, None] <= raw_front).all(-1) & (raw_front[:, None] < raw_front).any(-1)
    assert not dominates.any()


@pytest.mark.parametrize("name", SCALABLE_PROBLEMS)
def test_five_objective_front_and_tensor(name):
    problem = ManyObjective(name, n_obj=5)
    front = problem.get_pf(30, seed=41)
    assert front.shape == (30, 5)
    np.testing.assert_array_equal(front, problem.base.get_pf(30, seed=41))
    x = np.random.default_rng(9).uniform(problem.lbound, problem.ubound, (2, problem.n_var))
    t = torch.tensor(x, requires_grad=True)
    y = problem(t)
    np.testing.assert_allclose(y.detach(), problem(x), rtol=1e-9, atol=1e-9)
    assert torch.isfinite(torch.autograd.grad(y.sum(), t)[0]).all()


@pytest.mark.parametrize("name", CASES)
def test_against_moea_framework(name):
    p = get_problem(name, n_obj=5 if name.startswith("MAF") else None)
    np.testing.assert_allclose(
        p(np.array(CASES[name]["x"])), CASES[name]["f"], atol=1e-10, rtol=1e-10
    )


@pytest.mark.parametrize("name", ["DTLZ5", "DTLZ6", "DTLZ7", *[f"WFG{i}" for i in range(1, 10)]])
@pytest.mark.parametrize("m", [2, 5])
def test_against_pymoo(name, m):
    kwargs = {"k": max(4, 2 * (m - 1))} if name.startswith("WFG") else {}
    p = get_problem(name, n_obj=m, **kwargs)
    q = pymoo_problem(name.lower(), n_obj=m, n_var=p.n_var, **kwargs)
    x = np.random.default_rng(16).uniform(p.lbound, p.ubound, (12, p.n_var))
    np.testing.assert_allclose(p(x), q.evaluate(x), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("number", [14, 15])
def test_large_scale_linkage_and_subgroups(number):
    # PlatEMO default M=3, D=60 gives two subgroups of each size 5, 14, 8.
    p = get_problem(f"MaF{number}")
    assert p.n_var == 60
    u, v = 0.32, 0.73
    j = np.arange(3, 61) / 60
    linkage = 1 + (j if number == 14 else np.cos(j * np.pi / 2))
    tail = np.zeros(58)
    if number == 14:
        tail[10:38] = 1  # Rosenbrock minimum
    x = np.r_[u, v, (tail + 10 * u) / linkage]
    if number == 14:
        front = np.array([u * v, u * (1 - v), 1 - u])
    else:
        a, b = u * np.pi / 2, v * np.pi / 2
        front = 1 - np.array([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)])
    np.testing.assert_allclose(p(x)[0], front)
    # One perturbation in the middle objective also affects objective 1 in MaF15.
    x[12] += 0.5 / linkage[10]
    if number == 14:
        delta = (100 * (1.5**2 - 1) ** 2 + 0.25) / 28
        expected = front * [1, 1 + delta, 1]
    else:
        expected = front * [1 + 0.25 / 28, 1 + 0.25 / 28, 1]
    np.testing.assert_allclose(p(x)[0], expected)


def test_binary_deception_and_finite_pf():
    p = get_problem("ZDT5")
    x = np.random.default_rng(17).integers(0, 2, (10, 80))
    np.testing.assert_allclose(p(x), pymoo_problem("zdt5", normalize=False).evaluate(x))
    f = p.get_pf(100)
    assert f.shape == (31, 2)
    bits = np.ones((31, 80), dtype=bool)
    bits[:, :30] = np.arange(30) < np.arange(31)[:, None]
    np.testing.assert_allclose(p(bits), f)
    with pytest.raises(ValueError):
        p(np.full(80, 0.1))
    with pytest.raises(ValueError):
        p(torch.ones(80, requires_grad=True))


@pytest.mark.parametrize("method", ["moead", "nsga2", "smsemoa"])
def test_moea_binary_operators(method):
    from libmoon.solver.moea import solve_moea

    p = get_problem("ZDT5")
    result = solve_moea(p, method, budget=27, population_size=10)
    assert np.isin(result["evaluated_x"], [0, 1]).all()
    np.testing.assert_allclose(result["evaluated_y"], p(result["evaluated_x"]))
    assert result["hypervolume"] > 0


def test_discrete_disconnected_and_degenerate_fronts():
    assert len(get_problem("UF5").get_pf()) == 21
    a = get_problem("UF6").get_pf()[:, 0]
    assert np.all((a == 0) | ((a >= 0.25) & (a <= 0.5)) | (a >= 0.75))
    pf = get_problem("DTLZ7", n_obj=5).get_pf()
    assert np.allclose(pf[0], [0, 0, 0, 0, 10])
    for name in ["DTLZ5", "DTLZ6", "MaF6"]:
        front = get_problem(name, n_obj=5).get_pf()
        np.testing.assert_allclose(np.linalg.norm(front, axis=1), 1)
        np.testing.assert_allclose(front[:, 0], front[:, 1])
    p = get_problem("MaF9", n_obj=5)
    x = np.array([[0.0, 0.0], 1.2 * p.vertices[:2].mean(0), [3.0, 5.0]])
    mask = p.invalid_mask(x)
    assert mask.tolist() == [False, True, False]
    fixed = p.repair(x)
    assert not p.invalid_mask(fixed).any()
    np.testing.assert_array_equal(fixed[~mask], x[~mask])


@pytest.mark.parametrize(
    "name,params",
    [
        ("ZDT5", dict(n_var=33)),
        ("DTLZ7", dict(n_obj=5, n_var=4)),
        ("UF10", dict(n_var=4)),
        ("WFG3", dict(n_var=9, k=4)),
        ("WFG1", dict(n_obj=4, k=2)),
        ("MaF8", dict(n_var=4)),
        ("MaF14", dict(n_var=5)),
        ("MaF13", dict(n_obj=2)),
        ("UF1", dict(k=2)),
    ],
)
def test_invalid_dimensions(name, params):
    with pytest.raises(ValueError):
        get_problem(name, **params)
