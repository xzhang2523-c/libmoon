import numpy as np
import pytest
import torch

from libmoon.util import get_problem
from libmoon.problem.scuc import SCUC_PROBLEMS


@pytest.mark.parametrize("name,dim", SCUC_PROBLEMS.items())
def test_policy(name, dim, monkeypatch):
    p = get_problem(name.lower(), n_var=dim, n_obj=2)
    assert p.n_var == dim and p.n_obj == 2
    assert np.all(p.lbound == 0) and np.all(p.ubound == 1)
    with pytest.raises(ValueError):
        get_problem(name, n_var=dim + 1)
    with pytest.raises(ValueError):
        get_problem(name, normalize=True)
    for bad in (np.full(dim, np.nan), np.full(dim, 1.01), np.zeros(dim + 1)):
        with pytest.raises(ValueError):
            p(bad)
    with pytest.raises(ValueError, match="value-only"):
        p(torch.zeros(dim, requires_grad=True))
    monkeypatch.setattr(p, "solve", lambda x: dict(cost_usd=8, seconds=3, co2_t=4))
    expected = [[8, 3 if p.speed else 4]]
    np.testing.assert_equal(p(np.zeros((2, dim))), expected * 2)
    np.testing.assert_equal(p(torch.ones(dim)).numpy(), expected)
    np.testing.assert_equal(
        p.as_pymoo().evaluate(np.zeros((1, dim)), return_values_of=["F"]), expected
    )


def test_hourly_prices():
    a = get_problem("SCUC-GMLC-3D")
    b = get_problem("SCUC-GMLC-36D")
    x = np.array([0, 0.5, 1])
    np.testing.assert_equal(a.prices(x), np.repeat([0, 25, 100], 12))
    np.testing.assert_equal(a.prices(x), b.prices(x.repeat(12)))
    assert len(set(b.prices(np.linspace(0, 1, 36)))) == 36


@pytest.mark.integration
@pytest.mark.parametrize("name", SCUC_PROBLEMS)
def test_real_dispatch(name):
    if "RTS24" in name:
        pytest.importorskip("pypower")
    p = get_problem(name)
    z = p.solve(np.zeros(p.n_var))
    assert z["feasible"] and z["cost_usd"] > 0 and z["co2_t"] > 0
    if p.is_gmlc:
        assert z["p"].shape == (36, 158) and max(z["residuals"].values()) < 1e-4
    else:
        assert np.shape(z["dispatch"]) == (6, 32)
