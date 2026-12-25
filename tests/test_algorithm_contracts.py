"""Independent mathematical checks for algorithm branches and failure contracts."""
import math
import numpy as np
import pytest
import torch
from scipy.optimize import linprog
from libmoon.solver.gradient.methods.epo_solver import EPO_LP, EPOCore, adjustments
from libmoon.solver.gradient.methods.pmgda_solver import PMGDACore, PMGDASolver, solve_pmgda
from libmoon.solver.gradient.methods.moosvgd_solver import kernel_functional_rbf, get_svgd_gradient


@pytest.mark.parametrize('losses', [[0., 1.], [0., 0.], [-1., 2.], [np.nan, 1.]])
def test_epo_rejects_objectives_outside_positive_domain(losses):
    with pytest.raises(ValueError, match='positive|finite'):
        EPO_LP(2, 2, np.ones(2)).get_alpha(losses, np.eye(2))


@pytest.mark.parametrize('pref', [[0., 1.], [-1., 2.], [np.inf, 1.]])
def test_epo_rejects_invalid_preferences(pref):
    with pytest.raises(ValueError, match='positive|finite'):
        EPOCore(2, torch.tensor([pref]))


def test_epo_adjustments_without_arbitrary_log_clipping():
    losses = np.array([1e-8, 1.])
    r = np.array([2., 3.])
    weights = losses * r; probability = weights / weights.sum()
    entropy_gap = sum(p * math.log(2 * p) for p in probability)
    _, actual_mu, a = adjustments(losses, r)
    np.testing.assert_allclose(actual_mu, entropy_gap)
    np.testing.assert_allclose(a, r * (np.log(2 * probability) - entropy_gap))


@pytest.mark.parametrize('losses', [[1., 1.], [1., 3.]])
def test_epo_lp_against_independent_highs_formulation(losses):
    gram = np.array([[1., -.2], [-.2, 2.]])
    lp = EPO_LP(2, 2, np.ones(2))
    alpha = lp.get_alpha(np.array(losses), gram, C=True)
    p = np.asarray(losses) / np.sum(losses)
    divergence = np.sum(p * np.log(2*p))
    a = np.log(2*p) - divergence
    ca = gram @ a
    if divergence > 1e-4:
        active = (ca <= 0) | (np.asarray(losses) == max(losses))
        rhs = np.where(np.asarray(losses) == max(losses), 0, ca) if (ca > 0).any() else np.zeros(2)
        if not (ca > 0).any(): active = np.ones(2, dtype=bool)
        inequality, bound, c = -gram[active], -rhs[active], -ca
    else:
        inequality = np.vstack((-gram, -ca))
        bound = np.r_[np.zeros(2), -min(ca.max(), 0)]
        c = -gram.sum(axis=0)
    reference = linprog(c, A_ub=inequality, b_ub=bound, A_eq=np.ones((1,2)), b_eq=[1], bounds=(0,None), method='highs')
    assert reference.success
    assert c @ alpha == pytest.approx(reference.fun, abs=1e-7)
    assert (inequality @ alpha <= bound + 1e-7).all()
    assert alpha.sum() == pytest.approx(1.)


def test_epo_lp_failure_does_not_silently_change_algorithm(monkeypatch):
    import cvxpy as cp
    monkeypatch.setattr(cp.Problem, 'solve', lambda *a, **k: None)
    with pytest.raises(RuntimeError, match='EPO'):
        EPO_LP(2,2,np.ones(2)).get_alpha(np.ones(2), np.eye(2))


def test_pmgda_constructor_overrides_reach_core():
    from libmoon.problem.synthetic.zdt import ZDT1
    solver = PMGDASolver(ZDT1(n_var=3), torch.tensor([[.4,.6]]), sigma=.37, h_tol=.023)
    assert solver.pmgda_core.sigma == .37
    assert solver.pmgda_core.h_eps == .023


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable in this environment'))])
def test_pmgda_correction_matches_primal_lp_and_preserves_device(device):
    jac = torch.tensor([[2., 0.], [0., 1.]], dtype=torch.float64, device=device)
    jhf = torch.tensor([1., -1.], dtype=torch.float64, device=device)
    alpha = solve_pmgda(jac, jhf, 1., .01, .6)
    assert isinstance(alpha, torch.Tensor) and alpha.device == jac.device and alpha.dtype == jac.dtype
    direction = (alpha @ jac).detach().cpu().numpy()
    gradients = np.array([[2.,0.],[0.,1.],[2.,-1.]])
    unit = gradients / np.linalg.norm(gradients,axis=1,keepdims=True)
    a = np.c_[-gradients @ unit.T, [-1.,-1.,0.]]
    ref = linprog([0,0,0,1], A_ub=a, b_ub=[0,0,-.6*np.sqrt(5)],
                  A_eq=[[1,1,1,0]], b_eq=[1], bounds=[(0,None)]*3+[(None,None)], method='highs')
    assert ref.success
    assert (gradients[:2] @ -direction).max() == pytest.approx(ref.fun, abs=2e-6)
    assert gradients[-1] @ direction >= .6*np.sqrt(5)-2e-6
    assert np.linalg.norm(direction) <= 1+1e-6


def test_pmgda_zero_constraint_gradient_is_explicit():
    with pytest.raises(RuntimeError, match='constraint gradient'):
        solve_pmgda(torch.eye(2), torch.zeros(2), 1., .01, .5)


def test_svgd_kernel_retains_original_no_bracket_convention():
    values = torch.tensor([[0.,0.],[1.,0.],[0.,2.]], dtype=torch.float64)
    d = ((values[:,None] - values[None,:])**2).sum(dim=2)
    h = np.median(d.numpy()) / math.log(3)
    torch.testing.assert_close(kernel_functional_rbf(values, bandwidth=.7), torch.exp(-d/.7*h))


def test_svgd_transports_decision_gradients_between_particles():
    # Heterogeneous Jacobians make mixing coefficients at the receiving particle wrong.
    x = torch.tensor([[.1,.3],[.8,.7]], dtype=torch.float64, requires_grad=True)
    y = torch.stack((x[:,0]**2, 3*x[:,1]**2),dim=1)
    jac = torch.stack((torch.stack((2*x[:,0],torch.zeros(2)),dim=1),
                       torch.stack((torch.zeros(2),6*x[:,1]),dim=1)),dim=1).detach()
    d = ((y.detach()[:,None]-y.detach()[None,:])**2).sum(dim=2)
    h = float(np.median(d.numpy()))/math.log(2)
    kernel = torch.exp(-d / .7 * h)
    # Independent analytic MGDA for orthogonal gradients.
    a = jac[:,1,1]**2 / (jac[:,0,0]**2 + jac[:,1,1]**2)
    g = a[:,None]*jac[:,0] + (1-a[:,None])*jac[:,1]
    reference = []
    for i in range(2):
        attraction = sum(kernel[i,j]*g[j] for j in range(2))
        # .5 * grad_x_i sum_ab k_ab, with h held constant as in source code.
        repulsion_in_descent = sum(-2*h/.7*kernel[i,j]*((y[i]-y[j]) @ jac[i]) for j in range(2))
        reference.append((attraction+repulsion_in_descent)/2)
    actual = get_svgd_gradient(jac, x, y, bandwidth=.7)
    torch.testing.assert_close(actual, torch.stack(reference))


def test_svgd_singleton_has_no_repulsion():
    x = torch.tensor([[1.,2.]], requires_grad=True)
    y = x.square()
    jac = torch.tensor([[[2.,0.],[0.,4.]]])
    actual = get_svgd_gradient(jac, x, y)
    torch.testing.assert_close(actual, torch.tensor([[1.6,.8]]))


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_svgd_normalization_axis_and_raw_repulsion(device):
    # Unequal columns expose both a wrong normalization axis and normalization
    # accidentally applied to the kernel derivative. Reference uses full autograd.
    x = torch.tensor([[.2,.4],[.6,.7],[.9,.3]], dtype=torch.float64,
                     device=device, requires_grad=True)
    y = torch.stack((x[:,0]**2, 3*x[:,1]**2), dim=1)
    zero = torch.zeros(3, device=device, dtype=x.dtype)
    jac = torch.stack((torch.stack((2*x[:,0],zero),dim=1),
                       torch.stack((zero,6*x[:,1]),dim=1)),dim=1).detach()
    normalized = jac / jac.square().sum(dim=0, keepdim=True).sqrt().clamp_min(1e-12)
    a = normalized[:,1,1].square() / (normalized[:,0,0].square()+normalized[:,1,1].square())
    drift = a[:,None]*normalized[:,0] + (1-a[:,None])*normalized[:,1]
    kernel = torch.exp(-((y[:,None]-y[None,:])**2).sum(dim=2)/.7)
    repulsion = .5*torch.autograd.grad(kernel.sum(), x)[0]
    expected = (kernel.detach() @ drift + repulsion)/3
    actual = get_svgd_gradient(jac,x,y,bandwidth=.7,kernel_mode='fixed',gradient_normalization='particle_l2')
    torch.testing.assert_close(actual, expected)
    assert not torch.allclose(actual, get_svgd_gradient(jac,x,y,bandwidth=.7,kernel_mode='fixed'))
    assert actual.device == x.device and actual.dtype == x.dtype


def test_svgd_normalization_zero_columns_and_constructor_contract():
    from libmoon.problem.synthetic.zdt import ZDT1
    from libmoon.solver.gradient.methods.moosvgd_solver import MOOSVGDSolver
    prefs = torch.full((2,2),.5)
    solver = MOOSVGDSolver(ZDT1(n_var=3),prefs,gradient_normalization='particle_l2',n_epoch=2,tol=None)
    assert solver.core_solver.gradient_normalization == 'particle_l2'
    result = solver.solve(torch.tensor([[.2,.3,.4],[.7,.4,.8]]))
    assert np.isfinite(result['y']).all() and result['n_iter'] == 2
    x, y, jac = torch.zeros(2,3), torch.ones(2,2), torch.zeros(2,2,3)
    torch.testing.assert_close(get_svgd_gradient(jac,x,y,gradient_normalization='particle_l2'), x)
    with pytest.raises(ValueError, match='gradient_normalization'):
        MOOSVGDSolver(ZDT1(n_var=3),prefs,gradient_normalization='row')
    with pytest.raises(ValueError, match='gradient_normalization'):
        get_svgd_gradient(jac,x,y,gradient_normalization='row')


def test_step_tolerance_and_fixed_budget_have_explicit_metadata():
    from libmoon.solver.gradient.methods.base_solver import GradAggSolver
    from libmoon.problem.synthetic.zdt import ZDT1
    class Stationary(ZDT1):
        def _evaluate_torch(self, x): return x[:, :2] * 0 + 1
    problem = Stationary(n_var=2)
    prefs = torch.tensor([[.3,.7],[.7,.3]])
    x = torch.full((2,2), .5)
    stopped = GradAggSolver(problem,prefs,n_epoch=5,tol=1e-4).solve(x)
    fixed = GradAggSolver(problem,prefs,n_epoch=5,tol=None).solve(x)
    assert stopped['n_iter'] == 1 and stopped['stop_reason'] == 'step_tolerance'
    assert fixed['n_iter'] == 5 and fixed['stop_reason'] == 'max_epochs'
    assert len(stopped['y_history']) == len(stopped['step_norm_history']) == 1
    np.testing.assert_array_equal(stopped['y'], problem.evaluate(torch.tensor(stopped['x'])).numpy())


def test_step_tolerance_requires_every_particle_to_stagnate():
    from libmoon.solver.gradient.methods.base_solver import GradAggSolver
    from libmoon.problem.synthetic.zdt import ZDT1
    class Quadratic(ZDT1):
        def _evaluate_torch(self, x): return x.square() + 1
    solver = GradAggSolver(Quadratic(n_var=2), torch.full((2,2),.5), step_size=.01,n_epoch=2,tol=1e-5)
    result = solver.solve(torch.tensor([[0.,0.],[.8,.8]]))
    assert result['n_iter'] == 2 and result['stop_reason'] == 'max_epochs'


@pytest.mark.parametrize('sigma', [.1, .5, .9, 1.])
def test_pmgda_sigma_changes_the_correction_bound(sigma):
    jac = torch.eye(2, dtype=torch.float64)
    jhf = torch.tensor([1., -1.], dtype=torch.float64)
    direction = solve_pmgda(jac, jhf, 1., .01, sigma) @ jac
    assert float(jhf @ direction) >= sigma * math.sqrt(2) - 1e-6
    assert float(direction.norm()) <= 1 + 1e-6


def test_pmgda_prediction_tolerance_and_zero_objective_gradient():
    from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda
    jac = torch.tensor([[0.,0.],[0.,1.]], dtype=torch.float64)
    jhf = torch.tensor([0.,1.], dtype=torch.float64)
    torch.testing.assert_close(solve_pmgda(jac,jhf,.1,.1,.5) @ jac, solve_mgda(jac) @ jac)
    correction = solve_pmgda(jac,jhf,.1,.01,.5)
    assert torch.isfinite(correction).all()
    assert float((correction @ jac)[1]) >= .5 - 1e-6


def test_pmgda_lp_failure_is_explicit(monkeypatch):
    from libmoon.solver.gradient.methods import pmgda_solver
    monkeypatch.setattr(pmgda_solver.solvers, 'lp', lambda *a, **k: {'status':'unknown','x':None})
    with pytest.raises(RuntimeError, match='PMGDA correction LP failed'):
        solve_pmgda(torch.eye(2), torch.tensor([1.,-1.]), 1., .01, .5)


def test_pmgda_constraint_derivative_matches_finite_difference():
    from libmoon.solver.gradient.methods.pmgda_solver import constraint
    values = torch.tensor([.7,1.2,.3],dtype=torch.float64,requires_grad=True)
    pref = torch.tensor([.2,.3,.5],dtype=torch.float64)
    grad = torch.autograd.grad(constraint(values,pref).sum(),values)[0]
    numerical=[]
    for i in range(3):
        delta=torch.zeros_like(values);delta[i]=1e-6
        numerical.append(float((constraint(values+delta,pref)-constraint(values-delta,pref))/(2e-6)))
    np.testing.assert_allclose(grad.numpy(),numerical,rtol=1e-6,atol=1e-8)


def test_svgd_fixed_kernel_repels_stationary_particles():
    x = torch.tensor([[-.1],[.1]],dtype=torch.float64,requires_grad=True)
    y = torch.cat((x+1,1-x),dim=1)
    jac = torch.tensor([[[1.],[-1.]],[[1.],[-1.]]],dtype=torch.float64)
    gradient = get_svgd_gradient(jac,x,y,bandwidth=1.,kernel_mode='fixed')
    assert float(gradient[0,0]) > 0 and float(gradient[1,0]) < 0
    # Descent moves left particle left and right particle right.
    assert float((x - .01*gradient)[1] - (x - .01*gradient)[0]) > .2


@pytest.mark.parametrize('mode', ['legacy','fixed'])
def test_svgd_duplicate_particles_have_finite_zero_kernel_derivative(mode):
    values=torch.ones(3,2,requires_grad=True)
    kernel=kernel_functional_rbf(values,mode=mode)
    torch.testing.assert_close(kernel,torch.ones(3,3))
    torch.testing.assert_close(torch.autograd.grad(kernel.sum(),values)[0],torch.zeros(3,2))


def test_historical_epo_import_path_has_identical_contract():
    from libmoon.solver.gradient.methods.core.core_solver import EPO_LP as legacy
    assert legacy is EPO_LP


def test_pmgda_default_configuration_is_preserved_but_visible():
    from libmoon.problem.synthetic.zdt import ZDT1
    prefs=torch.tensor([[.4,.6]])
    solver=PMGDASolver(ZDT1(n_var=3),prefs)
    core=PMGDACore(3,prefs)
    assert solver.sigma == core.sigma == .95
    assert solver.h_tol == core.h_eps == .01
