"""Saved RE37 SVGD input landed exactly on the backend relative-gap limit."""
import numpy as np
import torch
from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda


def test_saved_three_objective_interior_solution():
    jac = np.array([
        [.683278744389806, -.8629050325484386, -.182786522911719, -.10100931962041863],
        [-.4436453003820687, .4428587446000365, .9932702460997088, .10250018414330227],
        [-.5162481706713374, .18227029096210542, -.21138501316496794, 1.],
    ])
    gram = jac @ jac.T
    reference = np.linalg.solve(gram, np.ones(3))
    reference /= reference.sum()
    assert (reference > 0).all()
    alpha = solve_mgda(torch.tensor(jac, dtype=torch.float64)).numpy()
    np.testing.assert_allclose(alpha, reference, rtol=0, atol=2e-11)
    assert alpha.min() >= 0 and abs(alpha.sum()-1) < 1e-15
    np.testing.assert_allclose(gram @ alpha, np.full(3, alpha @ gram @ alpha),
                               rtol=0, atol=2e-12)
