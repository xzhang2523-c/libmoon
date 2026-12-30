import hashlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from libmoon.problem.scuc import UC_PROBLEMS, fetch_uc_data
from libmoon.problem.scuc import commitment, instances
from libmoon.problem.scuc.commitment import dispatch, verify
from libmoon.problem.scuc.instances import Case, Unit
from libmoon.util import get_problem


@pytest.mark.parametrize("name", UC_PROBLEMS)
def test_registry_and_controls(name, tmp_path, monkeypatch):
    p = get_problem(name.lower(), data_dir=tmp_path)
    assert p.n_obj == 2 and p.n_var == 3
    blocks = [120, 87.5, 55] if p.network else [0, 2500, 5000]
    np.testing.assert_equal(p.controls([0, 0.5, 1]), np.repeat(blocks, p.hours // 3))
    with pytest.raises(FileNotFoundError, match="fetch_uc_data"):
        p.solve([0, 0, 0])
    for options in (dict(n_var=2), dict(n_obj=3), dict(seconds=0), dict(gap=-1),
                    dict(seed=1), dict(normalize=True)):
        with pytest.raises(ValueError):
            get_problem(name, **options)
    for bad in ([1, -1, 0], [1, 1], [1, 0, np.nan]):
        with pytest.raises(ValueError):
            p.solve(bad)
    with pytest.raises(ValueError, match="value-only"):
        p(torch.ones(3, requires_grad=True))
    monkeypatch.setattr(p, "solve", lambda x: dict(cost_usd=10, starts=2, peak_flow_mw=52))
    expected = [[10, 52 if p.network else 2]]
    np.testing.assert_equal(p(torch.zeros(3)).numpy(), expected)
    np.testing.assert_equal(p(np.zeros((2, 3))), expected * 2)
    np.testing.assert_equal(p.as_pymoo().evaluate(np.zeros((1, 3)), return_values_of=["F"]), expected)


def test_timeout_policy_for_batch_and_single_decisions(monkeypatch):
    problem = get_problem("PGLIB-UC-RTS", allow_incumbent=True)
    monkeypatch.setattr(instances, "urlopen", lambda *args, **kw: pytest.fail("network"))
    problem.case = object()

    def dispatch_checked(case, controls, *, gap, seconds, allow_incumbent):
        if not allow_incumbent:
            raise TimeoutError
        return dict(cost_usd=700, starts=4, status="time_limit", mip_gap=0.03)

    monkeypatch.setattr(commitment, "dispatch", dispatch_checked)
    np.testing.assert_equal(problem.evaluate(np.ones(3)), [[700, 4]])
    with pytest.raises(TimeoutError):
        problem.solve(np.ones(3), allow_incumbent=False)
    with pytest.raises(TypeError):
        get_problem("PGLIB-UC-RTS", allow_incumbent="false")


def test_fetch_is_explicit_and_checks_before_write_and_reuse(tmp_path, monkeypatch):
    raw = b"fixture"
    entry = ("fixture.json", "https://example.org/data", hashlib.sha256(raw).hexdigest())
    monkeypatch.setitem(instances.SOURCES, "fixture", entry)
    calls = []

    def request(url, timeout):
        calls.append(url)
        return io.BytesIO(b"invalid" if len(calls) == 1 else raw)

    monkeypatch.setattr(instances, "urlopen", request)
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_uc_data(tmp_path, ["fixture"])
    assert not list(tmp_path.iterdir())
    path = fetch_uc_data(tmp_path, ["fixture"])["fixture"]
    fetch_uc_data(tmp_path, ["fixture"])
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_uc_data(tmp_path, ["fixture"])
    assert calls == [entry[1]] * 2


def tiny_case():
    # Initially off for one hour. The two starts follow one and three hours off.
    unit = Unit("g", (2, 5, 10), (4, 10, 30), ((1, 10), (3, 40)),
                1, 1, 10, 10, 10, 10, -1, 0)
    green = np.zeros((6, 1))
    return Case((unit,), np.array([5, 0, 0, 0, 6, 6]), np.array([1, 0, 0, 0, 1, 1]),
                green, green)


def test_startup_tiers_cost_excludes_surcharge_and_verify_rejects_tampering():
    case = tiny_case()
    policy = np.full(6, 100.0)
    result = dispatch(case, policy, gap=0, seconds=10)
    np.testing.assert_equal(result["starts_by_hour"], [1, 0, 0, 0, 1, 0])
    assert result["cost_usd"] == pytest.approx(10 + 14 + 14 + 10 + 40)
    assert result["inner_objective"] == pytest.approx(result["cost_usd"] + 200)
    for key in ("commitment", "dispatch", "reserve", "renewable"):
        bad = {**result, key: result[key].copy()}
        bad[key][0, 0] -= 0.5
        with pytest.raises(RuntimeError, match="verification"):
            verify(case, bad, policy)


def test_timeout_never_becomes_a_success(monkeypatch):
    no_solution = SimpleNamespace(status=1, x=None, mip_gap=None)
    monkeypatch.setattr(commitment, "milp", lambda *a, **kw: no_solution)
    for accept in (False, True):
        with pytest.raises(TimeoutError):
            dispatch(tiny_case(), np.zeros(6), gap=0, seconds=20, allow_incumbent=accept)


@pytest.mark.integration
@pytest.mark.parametrize("name", UC_PROBLEMS)
def test_pinned_real_data(name):
    directory = os.getenv("LIBMOON_UC_DATA")
    if not directory:
        pytest.skip("Set LIBMOON_UC_DATA to the directory of the two verified inputs")
    problem = get_problem(name, data_dir=directory)
    case = problem.case
    if problem.network:
        assert case.grid.susceptance.shape == (39, 41)
        assert case.grid.loads.shape == (36, 29)
        z = problem.solve([1, 1, 1])
        assert z["outages_checked"] == 38 and z["cuts"] > 0
        assert z["peak_flow_mw"] <= 55 + 1e-4
        with pytest.raises(RuntimeError, match="line_limit"):
            verify(case, z, np.zeros(36))
    else:
        assert len(case.units) == 73 and case.renewable_max.shape == (48, 81)
        assert case.grid is None
        assert case.reserve.min() > 0
        assert case.demand.shape == (48,)
        if not os.getenv("LIBMOON_UC_FULL_SOLVE"):
            return
        z = problem.solve([0, 0, 0], allow_incumbent=True)
        assert z["renewable"].shape == (48, 81)
        assert z["starts"] == z["starts_by_hour"].sum()
    assert z["dispatch"].shape == (problem.hours, len(case.units))
    assert z["feasible"] and max(z["residuals"].values()) <= 1e-4


def test_cost_and_security_records():
    path = Path(__file__).resolve().parents[1] / "results" / "scuc" / "uc-benchmarks.json"
    records = json.loads(path.read_text(encoding="utf8"))
    assert {r["problem"] for r in records} == set(UC_PROBLEMS)
    for row in records:
        p = get_problem(row["problem"])
        np.testing.assert_allclose(p.controls(row["x"])[::p.hours // 3], row["controls"])
        assert row["feasible"] and row["max_residual"] < 1e-4
        if row["status"] == "solved":
            assert row["mip_gap"] <= row["target_gap"] + 1e-6
        else:
            assert row["status"] == "time_limit"
        if p.network:
            assert row["outages_checked"] == 38 and row["peak_flow_mw"] <= max(row["controls"]) + 1e-4
        else:
            assert row["inner_objective"] == pytest.approx(
                row["cost_usd"] + row["starts"] * row["controls"][0], rel=1e-4)
