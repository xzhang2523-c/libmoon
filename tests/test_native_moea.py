"""LibMOON evolutionary search must work even when the external backend is blocked."""
import json
import subprocess
import sys

import numpy as np
import pytest

from libmoon.solver.moea import MOEA_BACKENDS, MOEA_METHODS, solve_moea
from libmoon.solver.moea import native_survival as select
from libmoon.solver.moea.native_ops import (
    crowding, directions, dominates, hypervolume, nondominated, ranks,
)
from libmoon.solver.value_only_ea import (
    observed_front, paired_initial_design, resume_value_only, run_value_only,
)
from libmoon.util import get_problem


def test_every_native_solver_without_pymoo():
    code = """
import sys
sys.modules['pymoo'] = None
sys.modules['numba'] = None
from libmoon.solver.zeroth_order import MOEA_METHODS, solve_moea
from libmoon.util import get_problem
p = get_problem("VLMOP2", n_var=4)
for method in MOEA_METHODS:
    out = solve_moea(p, method, backend="libmoon", budget=43, population_size=10)
    assert out["backend"] == "libmoon" and out["point_evaluations"] == 43
    assert len(out["y"]) > 0
assert not any(s.startswith("pymoo.") for s in sys.modules)
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


@pytest.mark.parametrize("method", MOEA_METHODS)
def test_native_replay_matches_uninterrupted_run(tmp_path, method):
    p = get_problem("DTLZ2", n_obj=3)
    targets = [[0.2, 0.3, 0.9], [0.9, 0.3, 0.2]] if method.startswith("rnsga") else None
    options = dict(method=method, backend="libmoon", budget=62, population_size=15,
                   reference=[1.5] * 3, seed=32, ref_points=targets)
    result = solve_moea(p, **options)
    x, f = result["evaluated_x"], result["evaluated_y"]
    assert len(x) == 62
    assert (x >= p.lbound).all() and (x <= p.ubound).all()
    np.testing.assert_array_equal(x[:15], paired_initial_design(p.n_var, 15, 32))
    np.testing.assert_allclose(f, p.evaluate(x))
    expected = np.unique(f[~dominates(f).any(axis=0)], axis=0)
    np.testing.assert_array_equal(result["y"], expected)
    calls = []

    def measure(batch):
        calls.append(len(batch))
        return p.evaluate(batch)

    run_value_only(measure, identity="dtlz2", bounds=[p.lbound, p.ubound], n_obj=3,
                   output=tmp_path / "first", stop_after=35, **options)
    assert sum(calls) == 35
    cp = tmp_path / "first/checkpoint.json"
    assert json.loads(cp.read_text())["state"]["config"]["backend"] == "libmoon"
    report = resume_value_only(measure, cp, identity="dtlz2", output=tmp_path / "rest")
    assert report["backend"] == "libmoon" and sum(calls) == report["completed"] == 62
    assert report["backend_evaluations"] + report["pending_evaluated"] == 62
    end = tmp_path / "rest/checkpoint.json"
    state = json.loads(end.read_text())["state"]
    np.testing.assert_array_equal(state["x"], x)
    np.testing.assert_array_equal(state["y"], f)
    assert observed_front(end)["hypervolume"] == pytest.approx(result["hypervolume"])


@pytest.mark.parametrize("method", MOEA_METHODS)
def test_binary_encoding(method):
    p = get_problem("ZDT5")
    kwargs = dict(method=method, population_size=10, budget=37, backend="libmoon")
    if method == "gde3":
        with pytest.raises(ValueError, match="continuous"):
            solve_moea(p, **kwargs)
    else:
        out = solve_moea(p, **kwargs)
        assert np.isin(out["evaluated_x"], [0, 1]).all()
        np.testing.assert_allclose(p(out["evaluated_x"]), out["evaluated_y"])


@pytest.mark.parametrize("m", [2, 3, 4, 5])
def test_metrics_agree_with_independent_oracle(m):
    pytest.importorskip("pymoo")
    from pymoo.indicators.hv import HV
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

    f = np.random.default_rng(m).integers(0, 8, size=(27, m)) / 6
    f = np.vstack((f, f[:3]))
    expected = NonDominatedSorting().do(f, only_non_dominated_front=True)
    np.testing.assert_array_equal(np.sort(nondominated(f)), np.sort(expected))
    assert hypervolume(f, np.ones(m)) == pytest.approx(HV(ref_point=np.ones(m))(f))


def test_known_front_and_contribution():
    f = np.array([[0., 1.], [.49, .51], [.5, .5], [.51, .49], [1., 0.], [.8, .8]])
    np.testing.assert_array_equal(ranks(f), [0, 0, 0, 0, 0, 1])
    assert np.isinf(crowding(f[:5])[[0, 4]]).all()
    assert set(select.sms(f[:5], 4)) == {0, 1, 3, 4}
    assert set(select.nsga2(f[:5], 4)) == {0, 1, 3, 4}
    assert set(select.spea2(f[:5], 4)) == {0, 1, 3, 4}
    assert hypervolume(np.array([[0.2, 0.5], [0.5, 0.2], [1.2, 0.]]), np.ones(2)) == pytest.approx(0.55)


def test_reference_and_geometry_rules():
    grid = directions(3, 10, np.random.default_rng(8))
    assert len(np.unique(grid, axis=0)) == 10
    np.testing.assert_allclose(grid.sum(axis=1), 1)
    np.testing.assert_allclose(grid * 3, np.rint(grid * 3))
    target = np.array([[0.2, 0.3, 0.5]])
    rays = select.aspiration_grid(grid, target, np.zeros(3), np.ones(3))
    np.testing.assert_allclose(rays[:-3].mean(axis=0), target[0])
    np.testing.assert_array_equal(rays[-3:], np.eye(3))
    f = np.array([[0., 1.], [.5, .5], [1., 0.]])
    assert select.rnsga2(f, 1, f[[0]]).item() == 0
    assert select.rnsga2(f, 1, f[[2]]).item() == 2
    assert select.geometry(np.array([0.6, 0.8]), True) == pytest.approx(2.)
    assert select.geometry(np.array([0.5, 0.5]), False) == pytest.approx(1.)
    # APD favors the shorter point early and the direction-aligned point late.
    points = np.array([[.8, 0.], [.5, .4], [0., 1.]])
    assert set(select.rvea(points, np.eye(2), np.zeros(2), 0.0)) == {1, 2}
    assert set(select.rvea(points, np.eye(2), np.zeros(2), 1.0)) == {0, 2}


@pytest.mark.parametrize("method", ["nsga3", "unsga3", "rnsga3", "rvea", "ctaea"])
def test_non_lattice_and_degenerate_front(method):
    p = get_problem("DTLZ2", n_obj=3)
    p.evaluate = lambda x: np.ones((len(x), 3))
    with np.errstate(all="raise"):
        result = solve_moea(p, method, backend="libmoon", population_size=11, budget=47,
                            reference=[2, 2, 2])
    assert result["hypervolume"] == 1 and len(result["y"]) == 1


def test_constrained_archives_and_empty_feasible_set():
    p = get_problem("VLMOP2", n_var=3)
    p.n_cons = 2
    options = dict(method="C-TAEA", backend="libmoon", population_size=10, budget=67)

    def constraints(x):
        return np.column_stack([x[:, 0] - 0.2, x[:, 1] - 0.5])

    out = solve_moea(p, constraints=constraints, **options)
    assert 0 < out["feasible"].sum() < 67
    assert len(out["x"]) and (constraints(out["x"]) <= 0).all()
    out = solve_moea(p, constraints=lambda x: np.ones((len(x), 2)), **options)
    assert out["hypervolume"] == 0 and out["x"].shape == (0, 3)


def test_backend_contract_and_method_names():
    assert set(MOEA_BACKENDS) == {"pymoo", "libmoon"}
    p = get_problem("VLMOP2", n_var=3)
    with pytest.raises(ValueError, match="backend"):
        solve_moea(p, "NSGA-II", backend="unknown")
    out = solve_moea(p, "U-NSGA-III", backend="libmoon", budget=53)
    assert out["method"] == "unsga3"


def test_reference_niching_uses_all_three_axes():
    f = np.array([[0., 0., 1.], [0., 1., 0.], [1., 0., 0.], [0.01, 0.01, .98]])
    selected = select.nsga3(f, 3, np.eye(3), np.random.default_rng(9), np.zeros(3))
    assert set(selected) == {0, 1, 2}


@pytest.mark.parametrize("method", ["moead", "gde3"])
def test_neighbor_replacement_and_pairwise_competition(method):
    from libmoon.solver.moea.native import NativeMOEA
    from libmoon.solver.value_only_ea import _configuration

    config = _configuration("toy", [[0, 0], [1, 1]], 2, [2, 2], method, 1, 36, 12,
                            None, None, None, None, backend="libmoon")
    engine = NativeMOEA(config)
    parents = engine.ask()
    engine.tell(np.ones((12, 2)))
    children = engine.ask()
    if method == "moead":
        assert children.shape == (1, 2)
        expected = parents.copy()
        expected[engine.neighbors[engine.subproblem]] = children
        engine.tell(np.zeros((1, 2)))
        np.testing.assert_array_equal(engine.x, expected)
    else:
        # Every second trial is dominated by its own parent.
        trial_cost = np.repeat(2 * (np.arange(12) % 2)[:, None], 2, axis=1)
        engine.tell(trial_cost)
        expected = np.vstack((parents[1::2], children[::2]))
        assert sorted(map(tuple, engine.x)) == sorted(map(tuple, expected))


def test_both_backends_share_initial_design_and_reporting_archive():
    pytest.importorskip("pymoo", minversion="0.6.2")
    p = get_problem("VLMOP2", n_var=4)
    opts = dict(method="NSGA-III", population_size=12, budget=12, seed=6)
    native = solve_moea(p, **opts, backend="libmoon")
    default = solve_moea(p, **opts)
    assert default["backend"] == "pymoo"
    for key in ("x", "y", "evaluated_x", "evaluated_y", "reference"):
        np.testing.assert_array_equal(native[key], default[key])
    assert native["hypervolume"] == pytest.approx(default["hypervolume"])


def test_cli_supports_both_backends_and_disallows_switch_on_resume(monkeypatch, tmp_path):
    from libmoon.solver import value_only_cli
    from types import SimpleNamespace

    problem = SimpleNamespace(
        n_obj=2, identity="toy", bounds=[[0, 0], [1, 1]],
        evaluate=lambda x: np.column_stack((x[:, 0], 1 - x[:, 0] + x[:, 1])),
    )
    monkeypatch.setattr(value_only_cli, "REValueProblem", lambda *args: problem)
    np.savetxt(tmp_path / "ideal", [0, 0])
    np.savetxt(tmp_path / "nadir", [1, 2])
    cli = ["value_only_cli", "--re-source", "fixture", "--problem", "RE21"]
    monkeypatch.setattr(sys, "argv", cli + [
        "--output", str(tmp_path / "start"), "--backend", "libmoon",
        "--method", "GDE3", "--query-budget", "35", "--stop-after", "23",
        "--ideal-file", str(tmp_path / "ideal"), "--nadir-file", str(tmp_path / "nadir")])
    value_only_cli.main()
    followup = cli + ["--output", str(tmp_path / "end"), "--resume",
                      str(tmp_path / "start" / "checkpoint.json")]
    monkeypatch.setattr(sys, "argv", followup + ["--backend", "pymoo"])
    with pytest.raises(SystemExit):
        value_only_cli.main()
    monkeypatch.setattr(sys, "argv", followup)
    value_only_cli.main()
    report = json.loads((tmp_path / "end" / "result.json").read_text())
    assert report["completed"] == 35 and report["backend"] == "libmoon"
