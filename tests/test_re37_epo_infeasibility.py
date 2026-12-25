"""Three saved RE37 states where EPO's restricted direction set is empty."""

import json
from pathlib import Path

from libmoon.solver.gradient.methods import EPOSolveError

import numpy as np
import pytest
from scipy.optimize import linprog

from libmoon.solver.gradient.methods.epo_solver import EPO_LP

CASES = json.loads((Path(__file__).parent / "fixtures" / "re37_epo.json").read_text("utf-8"))


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_restricted_dominance_infeasible(case):
    """A common descent direction exists but the preference constraint excludes it."""
    losses = np.asarray(case["losses"])
    jac = np.asarray(case["jacobian"])
    weights = 1 / np.asarray(case["preference"])
    lp = EPO_LP(*jac.shape, weights)
    with pytest.raises(EPOSolveError, match="status infeasible") as failure:
        lp.get_alpha(losses, jac)
    exc = failure.value
    assert exc.status == "infeasible" and not exc.relaxed and exc.scaled
    assert "program" not in exc.to_dict()
    report = json.loads(json.dumps(exc.to_dict(include_lp=True), allow_nan=False))
    assert report["move"] == "dom" and report["mu"] < report["threshold"]
    assert report["program"]["inequalities"] == lp.last_lp_data["inequalities"].tolist()
    report["program"]["bounds"][0] = 999.
    assert exc.to_dict(include_lp=True)["program"]["bounds"][0] == 0.
    assert lp.last_move == "dom" and 0 < lp.mu_rl <= lp.eps == 1e-4
    assert lp.last_status == "infeasible" and lp.fallback_count == 0

    # Construct the unscaled constraints independently of the library.
    weighted = losses * weights
    p = weighted / weighted.sum()
    gap = p @ np.log(3 * p)
    assert lp.mu_rl == pytest.approx(gap, abs=1e-14)
    gram = jac @ jac.T
    coeff = gram @ (weights * (np.log(3 * p) - gap))
    rhs = min(coeff.max(), 0.0)
    witness = np.array([0.5, 0.5, 0.0])
    assert np.all(gram @ witness > 0) and coeff @ witness < rhs

    if case["id"].startswith("MOO"):
        # A convex average can meet its negative maximum only at the unique
        # maximizer. That vertex violates the second objective's inequality.
        assert rhs == coeff[0] < 0 and np.all(coeff[1:] < rhs)
        assert gram[1, 0] < 0
    else:
        # Two rows give incompatible lower and upper bounds on alpha[1].
        assert rhs == 0 and coeff[1] > 0 and gram[0, 1] < 0
        lower = -coeff[[0, 2]] / coeff[1]
        upper = -gram[0, [0, 2]] / gram[0, 1]
        assert np.all(lower > upper)
        # If alpha[0] and alpha[2] were both zero, the upper bound would
        # force alpha[1] to zero too, in contradiction with the simplex.

    # HiGHS independently measures the least uniform violation on the scaled
    # LP. This auxiliary diagnostic never supplies an update to the optimizer.
    d = lp.last_lp_data
    a, b = d["inequalities"], d["bounds"]
    result = linprog([0, 0, 0, 1], A_ub=np.column_stack((a, -np.ones(len(b)))),
                     b_ub=b, A_eq=[[1, 1, 1, 0]], b_eq=[1], bounds=(0, None), method="highs")
    assert result.success and result.fun > 1e-7
    assert result.fun == pytest.approx(case["minimum_scaled_slack"], rel=1e-8, abs=1e-11)
