import numpy as np
import pytest
import torch
from pymoo.problems import get_problem as reference_problem
from libmoon.problem.synthetic import dtlz
from libmoon.problem.synthetic.maf import MAF1
from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda
from libmoon.metrics import metrics


@pytest.mark.parametrize('number', [1, 2, 3, 4])
@pytest.mark.parametrize('n_obj', [2, 3, 5])
def test_dtlz_against_pymoo_and_finite_difference(number, n_obj):
    problem = getattr(dtlz, f'DTLZ{number}')(n_var=8, n_obj=n_obj)
    x = np.random.default_rng(12).uniform(.15, .9, (3, 8))
    expected = reference_problem(f'dtlz{number}', n_var=8, n_obj=n_obj).evaluate(x)
    np.testing.assert_allclose(problem.evaluate(x), expected, atol=1e-10)
    tensor = torch.tensor(x, requires_grad=True)
    np.testing.assert_allclose(problem.evaluate(tensor).detach(), expected, atol=1e-10)
    weights = torch.arange(1, n_obj + 1, dtype=torch.float64)
    derivative = torch.autograd.grad((problem.evaluate(tensor) * weights).sum(), tensor)[0].numpy()
    numerical = np.empty_like(x)
    for j in range(8):
        delta = np.zeros_like(x); delta[:, j] = 1e-6
        numerical[:, j] = ((reference_problem(f'dtlz{number}', n_var=8, n_obj=n_obj).evaluate(x + delta)
                            - reference_problem(f'dtlz{number}', n_var=8, n_obj=n_obj).evaluate(x - delta))
                           @ weights.numpy()) / 2e-6
    np.testing.assert_allclose(derivative, numerical, rtol=2e-5, atol=2e-5)


def test_dtlz4_legacy_alpha_is_explicit():
    x = np.full((2, 6), .7)
    np.testing.assert_allclose(dtlz.DTLZ4(n_var=6, alpha=20).evaluate(x),
                               reference_problem('dtlz4', n_var=6, n_obj=3, alpha=20).evaluate(x))


@pytest.mark.parametrize('n_obj', [2, 3, 5])
def test_maf1_front_and_backends(n_obj):
    problem = MAF1(n_var=8, n_obj=n_obj)
    x = np.random.default_rng(8).random((12, 8))
    x[:, n_obj - 1:] = .5
    values = problem.evaluate(x)
    np.testing.assert_allclose(values.sum(axis=1), n_obj - 1)
    np.testing.assert_allclose(problem.evaluate(torch.tensor(x)), values)
    front = problem.get_pf(100)
    np.testing.assert_allclose(front.sum(axis=1), n_obj - 1)
    assert ((front >= 0) & (front <= 1)).all()
    np.testing.assert_allclose(MAF1(n_var=8, n_obj=n_obj, scale=.5).evaluate(x), values / 2)


@pytest.mark.parametrize('jacobian', [ [[0., 0.], [1., 2.]], [[1., 0.], [2., 0.]],
    [[2., 0.], [1., 0.]], [[1., 0.], [-1., 0.]], [[1., 0.], [1., 0.]],
    [[0., 0.], [0., 0.]], [[1., 0.], [0., 1.], [-1., -1.]],
    [[1., 2.], [-1., 0.], [2., -3.], [-2., 1.]] ])
def test_mgda_satisfies_simplex_and_first_order_optimality(jacobian):
    jac = torch.tensor(jacobian, dtype=torch.float64)
    alpha = solve_mgda(jac)
    direction = alpha @ jac
    assert alpha.min() >= -1e-7
    assert alpha.sum().item() == pytest.approx(1., abs=1e-7)
    # KKT: no simplex vertex is a feasible descent direction at the solution.
    assert torch.min(jac @ direction - direction @ direction).item() >= -1e-5


def test_hv_analytic_union_dominance_and_reference():
    points = np.array([[.2, .8], [.6, .3], [.8, .9], [.2, .8], [2., 0.]])
    # Rectangles: .8*.2 + .4*.7 - .4*.2 = .36
    assert metrics.compute_hv(points, ref_point=[1, 1]) == pytest.approx(.36)
    assert metrics.compute_hv(points, 'ZDT1') == metrics.compute_hv(points, ref_point=[1.2, 1.2])
    assert metrics.compute_hv(np.empty((0, 2)), ref_point=[1, 1]) == 0
    with pytest.raises(ValueError):
        metrics.compute_hv(points, ref_point=[1, 1, 1])


def test_degenerate_metric_contracts():
    one = np.array([[1., 1.]])
    assert metrics.compute_spacing(one) == metrics.compute_sparsity(one) == 0
    for func in (metrics.compute_lmin, metrics.compute_soft_lmin):
        with pytest.raises(ValueError): func(one)
    with pytest.raises(ValueError): metrics.compute_cross_angle([[0., 0.]], [[1., 1.]])
    with pytest.raises(ValueError): metrics.compute_pbi([[1., 1.]], [[0., 0.]])
    with pytest.raises(ValueError): metrics.compute_inner_product(one, np.ones((3, 2)))
    with pytest.raises(ValueError): metrics.compute_span([[np.nan, 1.]])


def test_soft_distance_large_scale_and_gradient():
    points = torch.tensor([[0., 0.], [1000., 0.]], dtype=torch.float64, requires_grad=True)
    value = metrics.compute_soft_lmin(points)
    assert value.item() == pytest.approx(1000 - np.log(2) / 20)
    assert metrics.compute_soft_lmin(points.detach().numpy()) == pytest.approx(value.item())
    grad = torch.autograd.grad(value, points)[0]
    torch.testing.assert_close(grad, torch.tensor([[-1., 0.], [1., 0.]], dtype=torch.float64))


def test_maf1_known_point_from_inverted_simplex_definition():
    point = np.array([[.2, .3, .5, .5]])
    np.testing.assert_allclose(MAF1(n_var=4).evaluate(point), [[.94, .86, .2]])
