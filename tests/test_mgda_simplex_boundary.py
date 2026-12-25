"""QP status alone does not guarantee strictly nonnegative stored weights."""
import numpy as np
import pytest
import torch
from cvxopt import matrix
from libmoon.solver.gradient.methods.core import mgda_core


def test_roundoff_boundary_remains_certified(monkeypatch):
    monkeypatch.setattr(mgda_core.solvers, 'qp', lambda *a, **k: dict(
        status='optimal', x=matrix([.5, .5+2e-13, -2e-13]),
        **{'dual objective': .25-1e-13}))
    weights = mgda_core.solve_mgda(torch.tensor([[1.,0],[0,1],[2,2]],dtype=torch.float64))
    assert bool((weights >= 0).all())
    assert weights[2] == 0 and abs(float(weights.sum())-1) < 1e-15
    np.testing.assert_allclose(weights.numpy(), [.5,.5,0], atol=3e-13, rtol=0)


@pytest.mark.parametrize('weights,dual,message', [
    ([.5,.50000001,-1e-8], .25, 'infeasible'),
    ([.5,.5,0], .1, 'gap tolerance'),
    ([float('nan'),.5,.5], .25, 'infeasible'),
])
def test_reject_material_error(monkeypatch, weights, dual, message):
    monkeypatch.setattr(mgda_core.solvers, 'qp', lambda *a, **k: dict(
        status='optimal', x=matrix(weights), **{'dual objective':dual}))
    with pytest.raises(RuntimeError, match=message):
        mgda_core.solve_mgda(torch.eye(3, dtype=torch.float64))
