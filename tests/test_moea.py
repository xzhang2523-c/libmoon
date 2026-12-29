"""Check the LibMOON MOEA interface against the replayable backend."""

from importlib.util import find_spec
import json
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("pymoo", minversion="0.6.2")
from libmoon.solver.moea import MOEA_METHODS, solve_moea  # noqa: E402
from libmoon.solver.moea.backend import make_algorithm  # noqa: E402
from libmoon.solver.value_only_ea import observed_front, run_value_only  # noqa: E402
from libmoon.util import get_problem  # noqa: E402


@pytest.mark.parametrize("method", MOEA_METHODS)
@pytest.mark.parametrize("many", [False, True])
def test_box_and_checkpointed_paths_agree_including_last_partial_batch(tmp_path, method, many):
    if method.startswith("agemoea") and find_spec("numba") is None:
        pytest.skip("Install libmoon[value-only-ea] to exercise the AGE algorithms")
    p = get_problem("DTLZ2", n_obj=3) if many else get_problem("VLMOP2", n_var=4)
    ref = [1.2] * p.n_obj
    options = dict(seed=7, method=method, population_size=10, budget=27, reference=ref)
    calls = []
    evaluate = p.evaluate

    def counted(x):
        calls.append(len(x))
        return evaluate(x)

    p.evaluate = counted
    out = solve_moea(p, **options)
    assert out["point_evaluations"] == sum(calls) == 27
    if method == "smsemoa":
        assert calls == [10] + [1] * 17
    if method == "nsga2":
        assert calls == [10, 10, 7]
    assert np.all((p.lbound <= out["evaluated_x"]) & (out["evaluated_x"] <= p.ubound))
    np.testing.assert_allclose(evaluate(out["x"]), out["y"], atol=1e-12)
    y = out["evaluated_y"]
    assert not np.any((y[:, None] <= out["y"]).all(-1) & (y[:, None] < out["y"]).any(-1))

    folder = tmp_path / "logged"
    run_value_only(evaluate, bounds=[p.lbound, p.ubound], identity=p.problem_name,
                   n_obj=p.n_obj, output=folder, **options)
    saved = json.loads((folder / "checkpoint.json").read_text(encoding="utf8"))["state"]
    front = observed_front(folder / "checkpoint.json")
    np.testing.assert_array_equal(saved["x"], out["evaluated_x"])
    np.testing.assert_array_equal(saved["y"], out["evaluated_y"])
    np.testing.assert_array_equal(front["physical_x"], out["x"])
    np.testing.assert_array_equal(front["objective_vectors"], out["y"])
    assert out["hypervolume"] == pytest.approx(front["hypervolume"])


def test_zero_order_exports_the_same_evolutionary_solvers():
    from libmoon.solver import zeroth_order

    assert zeroth_order.solve_moea is solve_moea
    assert zeroth_order.MOEA_METHODS is MOEA_METHODS
    assert MOEA_METHODS[:3] == ("moead", "nsga2", "smsemoa")


def test_sms_removes_the_least_contributor_on_a_split_front():
    from pymoo.core.population import Population
    from pymoo.core.problem import Problem

    problem = Problem(n_var=2, n_obj=2)
    f = np.array([[0., 1.], [.49, .51], [.5, .5], [.51, .49], [1., 0.]])
    algorithm = make_algorithm(dict(method="smsemoa", population_size=4), f[:4])
    assert algorithm.n_offsprings == 1
    # The middle point adds 0.01 x 0.01. Its neighbors each add 0.49 x 0.01.
    keep = algorithm.survival.do(problem, Population.new(F=f), n_survive=4)
    assert set(map(tuple, keep.get("F"))) == set(map(tuple, f[[0, 1, 3, 4]]))


@pytest.mark.parametrize(("label", "method"), [
    ("MOEA/D", "moead"), ("NSGA-II", "nsga2"), ("SMS-EMOA", "smsemoa"),
    ("NSGDA2", "nsga2"), ("SMS-MOEA", "smsemoa"),
])
def test_labels_use_the_same_initial_population(label, method):
    p = get_problem("VLMOP2", n_var=2)
    initial = np.random.default_rng(6).random((6, 2))
    result = solve_moea(p, label, initial_design=initial, population_size=6, budget=6)
    assert result["method"] == method
    np.testing.assert_allclose(result["evaluated_x"], p.lbound + initial * (p.ubound - p.lbound))
    assert len(result["evaluated_y"]) == 6


def test_rejects_bad_inputs_before_search():
    p = get_problem("DTLZ2", n_obj=3)
    with pytest.raises(ValueError, match="lattice"):
        solve_moea(p, "moead", population_size=7)
    with pytest.raises(ValueError, match="lattice"):
        solve_moea(p, "moead", population_size=10, reference_partitions=20)
    with pytest.raises(ValueError, match="budget"):
        solve_moea(p, "nsga2", budget=2)
    with pytest.raises(ValueError, match="Choose"):
        solve_moea(p, "sobol")
    p.evaluate = lambda x: np.full((len(x), 3), np.inf)
    with pytest.raises(ValueError, match="finite"):
        solve_moea(p, "smsemoa")
    p.n_cons = 1
    with pytest.raises(ValueError, match="box"):
        solve_moea(p, "smsemoa")


def test_value_only_installation_does_not_require_botorch():
    code = """
import sys
sys.modules['botorch'] = None
sys.modules['gpytorch'] = None
from libmoon.solver.zeroth_order import MOEA_METHODS, solve_moea
from libmoon.util import get_problem
problem = get_problem('VLMOP2', n_var=2)
from importlib.util import find_spec
for method in MOEA_METHODS:
    if method.startswith("agemoea") and find_spec("numba") is None:
        continue
    result = solve_moea(problem, method, population_size=5, budget=10)
    assert result['point_evaluations'] == 10
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True)
