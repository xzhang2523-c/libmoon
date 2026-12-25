import importlib
import numpy as np
import pytest
import torch

pytest.importorskip('botorch')
from libmoon.solver.mobo.methods.numerics import (
    directional_ei_gradient, expected_improvement, greedy_ei_batch, normalize_objectives)
from libmoon.solver.mobo.surrogate_models import GaussianProcess


def test_dirhvei_chain_rule_against_autograd():
    torch.manual_seed(5)
    x = torch.randn(4, 2, dtype=torch.float64, requires_grad=True)
    a = torch.rand(3, 2, dtype=torch.float64)
    b = torch.rand(3, 2, dtype=torch.float64)
    mean = x @ a.T
    std = torch.exp(x @ b.T)
    incumbent = torch.ones_like(mean) * .3
    # Independent product-EI expression using torch.distributions.
    normal = torch.distributions.Normal(0., 1.)
    tau = (incumbent - mean) / std
    marginal = (incumbent - mean) * normal.cdf(tau) + std * normal.log_prob(tau).exp()
    reference = torch.autograd.grad(marginal.prod(dim=1).sum(), x)[0]
    actual = directional_ei_gradient(mean, std, incumbent, a.expand(4, -1, -1), std[..., None] * b)
    torch.testing.assert_close(actual, reference)


def test_mobo_constant_objectives_zero_variance_and_tied_selection():
    torch.testing.assert_close(normalize_objectives(torch.tensor([[2., 1.], [2., 3.]])),
                               torch.tensor([[0., 0.], [0., 1.]]))
    ei = expected_improvement(torch.tensor([[1., 3.]]), torch.zeros(1, 2), torch.tensor([[2., 2.]]))[0]
    torch.testing.assert_close(ei, torch.tensor([[1., 0.]]))
    assert len(set(greedy_ei_batch(torch.zeros(5, 5), 5))) == 5


@pytest.mark.parametrize('nu', [1, 3, 5, -1])
def test_gp_predictions_and_derivatives(nu):
    x = np.array([[.0, .1], [.3, .7], [.8, .2], [1., 1.]])
    y = np.column_stack((np.sin(x[:, 0]) + x[:, 1], x[:, 0] ** 2 - x[:, 1]))
    gp = GaussianProcess(2, 2, nu=nu)
    for model in gp.gps: model.optimizer = None  # isolate posterior derivatives from optimizer convergence
    gp.fit(x, y)
    query = np.array([[.13, .43], [.62, .51]])
    out = gp.evaluate(query, cal_grad=True)
    for i, model in enumerate(gp.gps):
        mean, std = model.predict(query, return_std=True)
        np.testing.assert_allclose(out['F'][:, i], mean, rtol=1e-9)
        np.testing.assert_allclose(out['S'][:, i], std, rtol=1e-8)
        for j in range(2):
            delta = np.zeros_like(query); delta[:, j] = 1e-5
            upper = model.predict(query + delta, return_std=True)
            lower = model.predict(query - delta, return_std=True)
            for k, key in enumerate(('dF', 'dS')):
                np.testing.assert_allclose(out[key][:, i, j], (upper[k] - lower[k]) / 2e-5, rtol=2e-4, atol=1e-5)


@pytest.mark.parametrize('method', ['dirhvego', 'pslmobo', 'psldirhvei'])
def test_mobo_complete_budget_and_objective_workflow(method):
    from libmoon.problem.synthetic.zdt import ZDT1
    names = dict(dirhvego='DirHVEGOSolver', pslmobo='PSLMOBOSolver', psldirhvei='PSLDirHVEISolver')
    default_dtype = torch.get_default_dtype()
    module = importlib.import_module('libmoon.solver.mobo.methods.' + method + '_solver')
    importlib.reload(module)
    assert torch.get_default_dtype() == default_dtype
    torch.manual_seed(42); np.random.seed(42)
    problem = ZDT1(n_var=3)
    x = torch.tensor([[.1, .2, .3], [.4, .8, .2], [.7, .3, .9], [.9, .7, .1]])
    options = dict(n_partitions=4, moead_iterations=2) if method == 'dirhvego' else dict(n_steps=2, n_pref_update=4, n_candidate=6)
    solver = getattr(module, names[method])(problem, x, MAX_FE=7, BATCH_SIZE=2, ref_point=[1.2, 10.], **options)
    result = solver.solve()
    assert list(result['hv']) == [4, 6, 7]
    assert result['x'].shape == (7, 3)
    assert np.isfinite(result['y']).all()
    assert ((result['x'] >= 0) & (result['x'] <= 1)).all()
    np.testing.assert_allclose(result['y'], problem.evaluate(result['x']))
    np.testing.assert_allclose(result['hv_ref'], [1.2, 10.])
    assert np.diff(list(result['hv'].values())).min() >= -1e-10
    with pytest.raises(ValueError): getattr(module, names[method])(problem, x, 3, 2)


def test_constant_objective_full_mobo_run():
    from libmoon.problem.synthetic.zdt import ZDT1
    from libmoon.solver.mobo.methods.pslmobo_solver import PSLMOBOSolver
    class Constant(ZDT1):
        def _evaluate_torch(self, x): return x.new_ones((len(x), 2))
    torch.manual_seed(11)
    solver = PSLMOBOSolver(Constant(n_var=2), torch.rand(4, 2), 5, 1,
                          n_steps=1, n_pref_update=3, n_candidate=3)
    result = solver.solve()
    assert np.isfinite(result['y']).all()
    assert len(result['x']) == 5
