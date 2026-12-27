"""Independent RE objective pairs and the normalization contract.

The two input/output rows per problem in re_cases.json were evaluated with
ryojitanabe/reproblems 7876b4e465eac381a256e461d1310b8bb2b92846 (Python).
Inputs use default_rng(25).uniform(.01, .99) mapped to physical coordinates.
RE91 reference evaluations used NumPy's legacy seed 0 in row order.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from libmoon.problem.engineering import RE_PROBLEMS
from libmoon.util import get_problem

CASES = json.loads((Path(__file__).parent / "fixtures" / "re_cases.json").read_text())
SIZES = {
    21: 1000,
    22: 1000,
    23: 1000,
    24: 1000,
    25: 1000,
    31: 1500,
    32: 1500,
    33: 1500,
    34: 1500,
    35: 1500,
    36: 28,
    37: 1500,
    41: 2000,
    42: 1999,
    61: 2999,
    91: 4500,
}


def test_complete_registry():
    assert set(CASES) == set(RE_PROBLEMS) == {f"RE{i}" for i in SIZES}


@pytest.mark.parametrize("name", CASES)
def test_official_raw_values_and_normalized_gradients(name):
    raw = get_problem(name, normalize=False)
    problem = get_problem(name.lower())
    x = np.array(CASES[name]["x"])
    expected = np.array(CASES[name]["f"])
    assert problem.normalize and not raw.normalize
    assert x.shape == (2, problem.n_var)
    assert np.all((problem.lbound <= x) & (x <= problem.ubound))
    np.testing.assert_allclose(raw.evaluate(x), expected, rtol=1e-11, atol=1e-11)
    scaled = (expected - problem.ideal) / (problem.nadir - problem.ideal)
    np.testing.assert_allclose(problem(x), scaled, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(problem(x[0]), scaled[:1], rtol=1e-10, atol=1e-10)
    t = torch.tensor(x, requires_grad=True)
    y = problem(t)
    np.testing.assert_allclose(y.detach(), scaled, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(problem.denormalize_objectives(y), raw(t))
    assert torch.isfinite(torch.autograd.grad(y.sum(), t)[0]).all()
    assert problem(t.float()).dtype == torch.float32
    np.testing.assert_array_equal(t.detach(), x)


@pytest.mark.parametrize("name", CASES)
def test_entire_reference_front_uses_one_scale(name):
    p = get_problem(name)
    raw = get_problem(name, normalize=False)
    front = p.get_pf()
    original = raw.get_pf()
    assert front.shape == (SIZES[int(name[2:])], int(name[2]))
    assert np.isfinite(front).all() and ((0 <= front) & (front <= 1)).all()
    np.testing.assert_array_equal(front.min(0), np.zeros(p.n_obj))
    np.testing.assert_array_equal(front.max(0), np.ones(p.n_obj))
    np.testing.assert_array_equal(p.ideal, original.min(0))
    np.testing.assert_array_equal(p.nadir, original.max(0))
    np.testing.assert_allclose(p.denormalize_objectives(front), original, atol=1e-9)
    np.testing.assert_allclose(
        p.get_pf(13, seed=42), p.normalize_objectives(raw.get_pf(13, seed=42))
    )
    tensor = torch.tensor(original, dtype=torch.float32)
    scaled = p.normalize_objectives(tensor)
    assert scaled.min().item() == 0 and scaled.max().item() == 1
    # A caller can edit the returned arrays without corrupting cached front data.
    original[0] = np.nan
    assert np.isfinite(raw.get_pf()).all()


def test_normalization_does_not_clip_or_depend_on_other_candidates():
    p = get_problem("RE21")
    outside = np.stack((p.ideal - (p.nadir - p.ideal), 2 * p.nadir - p.ideal))
    np.testing.assert_allclose(p.normalize_objectives(outside), [[-1, -1], [2, 2]])
    x = np.array(CASES["RE21"]["x"])
    np.testing.assert_allclose(p(x[::-1]), p(x)[::-1])
    with pytest.raises(TypeError):
        get_problem("RE34", normalize="False")
    with pytest.raises(ValueError):
        get_problem("RE42", n_obj=2)
    with pytest.raises(ValueError):
        p.normalize_objectives(np.zeros(3))
    with pytest.raises(ValueError):
        p.get_pf(0)


def test_re91_noise_is_explicit_and_local():
    x = np.array(CASES["RE91"]["x"])
    state = np.random.get_state()
    default = get_problem("RE91")
    a = default(x)
    np.testing.assert_array_equal(default(x), a)
    assert not np.array_equal(a, get_problem("RE91", seed=7)(x))
    random_problem = get_problem("RE91", seed=None)
    assert not np.array_equal(random_problem(x), random_problem(x))
    np.testing.assert_array_equal(np.random.get_state()[1], state[1])
    assert np.random.get_state()[2:] == state[2:]


@pytest.mark.parametrize("name,decision", [("RE22", [1, 0, 1]), ("RE33", [77, 77, 1200, 15])])
def test_singular_designs_raise(name, decision):
    with pytest.raises(ValueError, match="singular"):
        get_problem(name)(np.array(decision))
