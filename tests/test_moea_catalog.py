"""Verify the pymoo adapters, including replay across a partial generation."""

import json
from importlib import import_module
from importlib.util import find_spec

import numpy as np
import pytest

pytest.importorskip("pymoo", minversion="0.6.2")
from libmoon.solver.moea import MOEA_METHODS, solve_moea  # noqa: E402
from libmoon.solver.moea.backend import canonical_method, make_algorithm  # noqa: E402
from libmoon.solver.value_only_ea import (  # noqa: E402
    paired_initial_design, resume_value_only, run_value_only,
)
from libmoon.util import get_problem  # noqa: E402


NEW = {
    "NSGA-III": "nsga3.NSGA3",
    "U-NSGA-III": "unsga3.UNSGA3",
    "R-NSGA-II": "rnsga2.RNSGA2",
    "R-NSGA-III": "rnsga3.RNSGA3",
    "SPEA2": "spea2.SPEA2",
    "RVEA": "rvea.RVEA",
    "AGE-MOEA": "age.AGEMOEA",
    "AGE-MOEA2": "age2.AGEMOEA2",
    "C-TAEA": "ctaea.CTAEA",
    "GDE3": "gde3.GDE3",
}


@pytest.mark.parametrize("label, upstream", NEW.items())
def test_dispatch_and_replay(tmp_path, label, upstream):
    if label.startswith("AGE") and find_spec("numba") is None:
        pytest.skip("AGE methods require numba")
    p = get_problem("VLMOP2", n_var=4)
    targets = [[0.1, 0.8], [0.8, 0.1]] if label.startswith("R-") else None
    options = dict(method=label, population_size=10, budget=43, seed=5,
                   reference=[1.1, 1.1], ref_points=targets)
    out = solve_moea(p, **options)
    assert out["method"] == canonical_method(label) in MOEA_METHODS
    charges = []

    def measure(x):
        charges.append(len(x))
        return p.evaluate(x)

    run_value_only(measure, identity="test", bounds=[p.lbound, p.ubound], n_obj=2,
                   output=tmp_path / "first", stop_after=24, **options)
    cp = tmp_path / "first/checkpoint.json"
    config = json.loads(cp.read_text())["state"]["config"]
    algorithm = make_algorithm(config, np.asarray(config["initial_unit_design"]))
    cls = type(algorithm)
    assert f"{cls.__module__}.{cls.__name__}" == f"pymoo.algorithms.moo.{upstream}"
    if targets:
        np.testing.assert_array_equal(algorithm.survival.ref_points, targets)
    assert sum(charges) == 24
    resume_value_only(measure, cp, identity="test", output=tmp_path / "last")
    assert sum(charges) == 43
    state = json.loads((tmp_path / "last/checkpoint.json").read_text())["state"]
    np.testing.assert_array_equal(state["x"], out["evaluated_x"])
    np.testing.assert_array_equal(state["y"], out["evaluated_y"])


@pytest.mark.parametrize("method", ["nsga3", "unsga3", "rvea", "ctaea", "rnsga3"])
def test_non_lattice_size_and_repeated_seed(method):
    p = get_problem("DTLZ2", n_obj=3)
    opts = dict(method=method, population_size=11, budget=35, seed=11, reference=[2]*3)
    first = solve_moea(p, **opts)
    second = solve_moea(p, **opts)
    assert first["evaluated_y"].shape == (35, 3)
    np.testing.assert_array_equal(first["evaluated_x"], second["evaluated_x"])


def test_ctaea_constrained_archive_counts_even_infeasible_queries():
    p = get_problem("VLMOP2", n_var=3)
    p.n_cons = 2

    def inequalities(x):
        return np.column_stack((x[:, 0] - 0.5, -x[:, 1]))

    out = solve_moea(p, "C-TAEA", population_size=12, budget=53, constraints=inequalities)
    assert out["point_evaluations"] == 53
    np.testing.assert_array_equal(out["evaluated_g"], inequalities(out["evaluated_x"]))
    assert 0 < out["feasible"].sum() < 53
    assert len(out["x"]) and (inequalities(out["x"]) <= 0).all()
    feasible_y = out["evaluated_y"][out["feasible"]]
    assert not np.any((feasible_y[:, None] <= out["y"]).all(-1) &
                      (feasible_y[:, None] < out["y"]).any(-1))
    out = solve_moea(p, "ctaea", population_size=12, budget=26,
                     constraints=lambda x: np.ones((len(x), 2)))
    assert out["x"].shape == (0, 3) and out["y"].shape == (0, 2)
    assert out["hypervolume"] == 0.0


@pytest.mark.parametrize("method, kwargs, error", [
    ("rnsga2", {"ref_points": [[1]]}, "ref_points"),
    ("rnsga3", {"ref_points": [[1, np.inf]]}, "ref_points"),
    ("rnsga3", {"ref_points": [[1, 0], [0, 1]]}, "population_size"),
    ("nsga3", {"ref_points": [[0.5, 0.5]]}, "ref_points"),
    ("rvea", {"reference_partitions": 7}, "lattice"),
    ("gde3", {"population_size": 3}, "at least 4"),
    ("ctaea", {"constraints": lambda x: np.zeros((len(x), 3))}, "finite constraints"),
])
def test_invalid_options(method, kwargs, error):
    with pytest.raises(ValueError, match=error):
        solve_moea(get_problem("VLMOP2", n_var=3), method, **kwargs)


def test_gde3_rejects_binary_representation():
    with pytest.raises(ValueError, match="continuous"):
        solve_moea(get_problem("ZDT5"), "GDE3", reference=[40, 50])


@pytest.mark.parametrize("label, upstream", NEW.items())
def test_three_generations_match_direct_pymoo(label, upstream):
    """An independent pymoo loop with identical bounds, sampling and seed."""
    if label.startswith("AGE") and find_spec("numba") is None:
        pytest.skip("AGE methods require numba")
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize
    from pymoo.util.ref_dirs import get_reference_directions

    p = get_problem("VLMOP2", n_var=4)
    history = []

    class UnitProblem(Problem):
        def _evaluate(self, x, out, **kwargs):
            physical = p.lbound + x * (p.ubound - p.lbound)
            history.extend(physical.copy())
            out["F"] = p.evaluate(physical)

    module, name = upstream.split(".")
    factory = getattr(import_module("pymoo.algorithms.moo." + module), name)
    settings = dict(sampling=paired_initial_design(4, 10, seed=2))
    if label in ("NSGA-III", "U-NSGA-III", "C-TAEA", "RVEA"):
        settings["ref_dirs"] = get_reference_directions("das-dennis", 2, n_partitions=9)
    elif label == "R-NSGA-III":
        settings["pop_per_ref_point"] = 8
    else:
        settings["pop_size"] = 10
    if label.startswith("R-"):
        settings["ref_points"] = np.array([[0.5, 0.5]])
    direct = factory(**settings)
    minimize(UnitProblem(n_var=4, n_obj=2, xl=np.zeros(4), xu=np.ones(4)),
             direct, termination=("n_gen", 3), seed=2, verbose=False)
    out = solve_moea(p, label, population_size=10, budget=30, seed=2)
    np.testing.assert_array_equal(out["evaluated_x"], history)


@pytest.mark.parametrize("label", [key for key in NEW if key != "GDE3"])
def test_binary_objectives_remain_discrete(label):
    if label.startswith("AGE") and find_spec("numba") is None:
        pytest.skip("AGE methods require numba")
    p = get_problem("ZDT5")
    out = solve_moea(p, label, population_size=10, budget=47)
    assert np.isin(out["evaluated_x"], [0, 1]).all()
    np.testing.assert_allclose(out["evaluated_y"], p(out["evaluated_x"]))


def test_numba_is_optional_for_other_methods(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "numba", None)
    p = get_problem("VLMOP2", n_var=3)
    with pytest.raises(ImportError, match="value-only-ea"):
        solve_moea(p, "AGE-MOEA")
    assert solve_moea(p, "SPEA2", population_size=8, budget=20)["point_evaluations"] == 20
