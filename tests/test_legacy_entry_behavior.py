"""Finite behavior checks for retained legacy entries, without downloading data."""
import importlib

import numpy as np
import pytest
import torch

from libmoon.model.policy_model import Policy
from libmoon.problem.morl.deep_sea_treasure import DeepSeaTreasure
from libmoon.problem.morl.fruit_tree import FRUITS, FruitTree
from libmoon.problem.morl.mo_env import MultiObjectiveEnv
from libmoon.problem.synthetic.fi import F1, F7
from libmoon.problem.synthetic.ml_problem import MODM, MOOGaussian


def test_legacy_default_environment_and_unknown_name():
    env = MultiObjectiveEnv()
    env.reset()
    np.testing.assert_array_equal(env.observe(), [0, 0])
    state, reward, terminal = env.step(1)
    np.testing.assert_array_equal(state, [1, 0])
    np.testing.assert_allclose(reward, [.7, -1.])
    assert terminal
    with pytest.raises(ValueError, match='environment'):
        MultiObjectiveEnv('not-a-task')


def test_deep_sea_bounds_obstacles_treasure_and_reset():
    env = DeepSeaTreasure()
    for action in (0, 2):
        state, reward, terminal = env.step(action)
        np.testing.assert_array_equal(state, [0, 0])
        np.testing.assert_array_equal(reward, [0, -1])
        assert not terminal
    # Reach water at (6, 6), then attempt to enter an actual -10 rock cell.
    for action in [3] * 6 + [1] * 6:
        state, reward, terminal = env.step(action)
        assert not terminal
    state, reward, terminal = env.step(2)
    np.testing.assert_array_equal(state, [6, 6])
    np.testing.assert_array_equal(reward, [0., -1.])
    assert not terminal
    _, reward, terminal = env.step(1)
    np.testing.assert_array_equal(reward, [19.6, -1.])
    assert terminal
    assert env.reward_spec[0][1] >= reward[0]
    env.reset()
    assert not env.terminal
    np.testing.assert_array_equal(env.current_state, [0, 0])


@pytest.mark.parametrize('depth,name', [(5, 'ft5'), (6, 'ft'), (7, 'ft7')])
def test_fruit_tree_paths_match_published_leaf_table(depth, name):
    wrapper = MultiObjectiveEnv(name)
    assert isinstance(wrapper.env, FruitTree)
    assert wrapper.state_spec == wrapper.env.state_spec
    assert wrapper.action_spec == wrapper.env.action_spec
    assert wrapper.reward_spec == wrapper.env.reward_spec
    for leaf in (0, 1, 2**depth - 1):
        wrapper.reset()
        bits = [(leaf >> shift) & 1 for shift in reversed(range(depth))]
        position = 0
        for level, action in enumerate(bits, 1):
            state, reward, terminal = wrapper.step(action)
            position = position * 2 + action
            np.testing.assert_array_equal(state, [level, position])
            assert terminal == (level == depth)
            if level < depth:
                np.testing.assert_array_equal(reward, np.zeros(6))
        np.testing.assert_array_equal(reward, FRUITS[str(depth)][leaf])


@pytest.mark.parametrize('specs', [False, True])
def test_policy_supports_integer_dimensions_and_legacy_environment_specs(specs):
    env = MultiObjectiveEnv('dst')
    model = Policy(env.state_spec, env.action_spec) if specs else Policy(2, 4)
    with torch.no_grad():
        model.base_model[-1].weight.zero_()
        model.base_model[-1].bias.copy_(torch.tensor([0., 1., 3., -1.]))
    states = torch.tensor([[0., 0.], [1., 2.], [3., 1.]])
    assert model(states, stochastic=False).tolist() == [2, 2, 2]
    torch.manual_seed(3)
    expected = torch.multinomial(torch.softmax(torch.tensor([0., 1., 3., -1.]), 0).expand(3, -1), 1)
    torch.manual_seed(3)
    torch.testing.assert_close(model(states), expected, rtol=0, atol=0)


@pytest.mark.parametrize('environment', ['dst', 'ft5'])
@pytest.mark.parametrize('stochastic', [False, True])
def test_legacy_environment_accepts_its_policy_tensor_action(environment, stochastic):
    env = MultiObjectiveEnv(environment)
    env.reset()
    policy = Policy(env.state_spec, env.action_spec)
    action = policy(torch.as_tensor(env.observe(), dtype=torch.float32), stochastic=stochastic)
    state, reward, terminal = env.step(action)
    assert len(state) == 2 and np.isfinite(reward).all() and isinstance(terminal, bool)


@pytest.mark.parametrize('n_var', [3, 6])
def test_f1_numpy_torch_agree_with_independent_objectives_and_derivatives(n_var):
    problem = F1(n_var)
    assert problem.get_number_variable == n_var
    x = np.linspace(.1, .9, 2 * n_var).reshape(2, n_var)
    residuals = np.square(x[:, 1:] - np.square(2 * x[:, :1] - 1))
    even, odd = residuals[:, ::2].mean(1), residuals[:, 1::2].mean(1)
    expected = np.column_stack(((1 + odd) * x[:, 0],
                               (1 + even) * (1 - np.sqrt(x[:, 0] / (1 + even)))))
    np.testing.assert_allclose(problem.evaluate(x), expected, rtol=0, atol=1e-14)
    inputs = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    torch.testing.assert_close(problem.evaluate(inputs), torch.from_numpy(expected), rtol=0, atol=1e-14)
    assert torch.autograd.gradcheck(problem.evaluate, (inputs,))


def test_f7_has_a_working_base_problem_interface():
    problem = F7()
    assert problem.get_number_variable == problem.n_obj == 2
    x = np.array([[.4, -.6], [-.2, .5], [.5, .4]])
    a, b = -x[:, 0], -x[:, 1]
    c1, c2 = np.maximum(np.tanh(.5 * x[:, 0]), 0), np.maximum(np.tanh(-.5 * x[:, 1]), 0)
    h1 = np.log(np.maximum(np.abs(.5 * a - 7) - np.tanh(b), .000005)) + 6
    h2 = np.log(np.maximum(np.abs(.5 * a + 3) - np.tanh(b) + 2, .000005)) + 6
    g1 = ((a + 7)**2 + .1 * (b**2 - 8)**2) / 10 - 20
    g2 = ((a - 7)**2 + .1 * (b**2 - 8)**2) / 10 - 20
    expected = np.column_stack((c1 * h1 + c2 * g1, c1 * h2 + c2 * g2))
    inputs = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    torch.testing.assert_close(problem.evaluate(inputs), torch.from_numpy(expected), rtol=0, atol=1e-12)
    np.testing.assert_allclose(problem.evaluate(x), expected, rtol=0, atol=1e-12)
    assert torch.autograd.gradcheck(problem.evaluate, (inputs,))


def test_gaussian_objectives_and_default_front_have_independent_kl_reference():
    for problem in (MOOGaussian(), MODM(n_var=3)):
        dim = problem.n_var
        x = torch.tensor([[.2] * dim, [.7] * dim])
        expected = torch.stack((.5 * x.square().sum(1), .5 * (x - 1).square().sum(1)), 1)
        torch.testing.assert_close(problem.evaluate(x), expected)
        front = problem._get_pf(5)
        t = np.linspace(0, 1, 5)
        np.testing.assert_allclose(front, .5 * dim * np.column_stack((t**2, (1-t)**2)), atol=1e-7)


def test_gaussian_multidimensional_values_and_front_sum_per_coordinate():
    problem = MOOGaussian(n_var=3)
    x = torch.tensor([[.1, .2, .3], [.9, .8, .7]], dtype=torch.float64, requires_grad=True)
    expected = torch.stack((x.square().sum(1) / 2, (x - 1).square().sum(1) / 2), dim=1)
    torch.testing.assert_close(problem.evaluate(x), expected)
    assert torch.autograd.gradcheck(problem.evaluate, (x,))
    t = np.linspace(0., 1., 7)
    np.testing.assert_allclose(problem._get_pf(7), 1.5 * np.column_stack((t**2, (1-t)**2)), atol=1e-12)


def test_modm_unequal_means_and_covariances_front_matches_independent_kl():
    means = [np.array([.2, -1.], dtype=np.float64), np.array([1.3, .4], dtype=np.float64)]
    covariances = [np.array([[2., .2], [.2, .8]]), np.array([[.6, -.1], [-.1, 1.7]])]
    problem = MODM(n_var=2, mu1=torch.tensor(means[0]), Sigma1=torch.tensor(covariances[0]),
                   mu2=torch.tensor(means[1]), Sigma2=torch.tensor(covariances[1]))
    precision = [np.linalg.inv(covariance) for covariance in covariances]
    expected = []
    for t in np.linspace(0., 1., 7):
        x = np.linalg.solve((1-t) * precision[0] + t * precision[1],
                            (1-t) * precision[0] @ means[0] + t * precision[1] @ means[1])
        row = []
        for mu, sigma, inv in zip(means, covariances, precision):
            delta = x - mu
            row.append(.5 * (np.trace(inv) + delta @ inv @ delta - 2 + np.linalg.slogdet(sigma)[1]))
        expected.append(row)
    np.testing.assert_allclose(problem._get_pf(7), expected, rtol=0, atol=1e-11)
    x = torch.tensor([[.3, -.2], [.7, 1.]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(problem.evaluate, (x,))


@pytest.mark.parametrize('module_name', ['vae', 'moo_vae'])
def test_vae_finite_backward_loss_reference_and_state_reload(module_name):
    module = importlib.import_module('libmoon.problem.synthetic.' + module_name)
    model = module.VAE(784, 8, 3) if module_name == 'vae' else module.VAE(z_dim=3)
    x = torch.linspace(.05, .95, 2 * 784).reshape(2, 784)
    output, mu, logvar = model(x)
    loss_fn = module.loss_function if module_name == 'vae' else module.vae_loss
    expected = -(x * output.log() + (1-x) * torch.log1p(-output)).sum()
    expected += .5 * (mu.square() + logvar.exp() - logvar - 1).sum()
    torch.testing.assert_close(loss_fn(output, x, mu, logvar), expected)
    original = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    optimizer.zero_grad()
    loss_fn(output, x, mu, logvar).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert any(not torch.equal(v, original[k]) for k, v in model.state_dict().items())
    restored = module.VAE(784, 8, 3) if module_name == 'vae' else module.VAE(z_dim=3)
    restored.load_state_dict(model.state_dict())
    state = torch.get_rng_state()
    expected = model(x)
    torch.set_rng_state(state)
    for actual, wanted in zip(restored(x), expected):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    if module_name == 'moo_vae':
        torch.manual_seed(4)
        generated = module.evaluate_vae(mu, logvar, model)
        torch.manual_seed(4)
        torch.testing.assert_close(generated, model.generate_img(model.reparameterize(mu, logvar)), rtol=0, atol=0)


def test_moo_vae_trainer_uses_constructor_latent_dimension_and_real_update():
    from libmoon.problem.synthetic.moo_vae import VAETrainer
    trainer = VAETrainer(z_dim=3, lr=.001)
    assert trainer.vae.encoder.fc_mu.out_features == 3
    images = torch.full((2, 1, 28, 28), .4)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(images, torch.zeros(2)), batch_size=2)
    before = [p.clone() for p in trainer.vae.parameters()]
    mu, logvar, history = trainer.train_vae(loader, loader, epochs=1, pref0=.3)
    assert mu.shape == logvar.shape == (2, 3) and len(history) == 1
    assert np.isfinite(history).all()
    assert any(not torch.equal(a, b) for a, b in zip(before, trainer.vae.parameters()))
    assert trainer.evaluate_vae(mu, logvar).shape == (2, 784)


def test_legacy_vae_training_helper_performs_one_real_generated_batch():
    from libmoon.problem.synthetic.vae import VAE, train_vae
    model = VAE(784, 8, 3)
    data = torch.utils.data.TensorDataset(torch.full((2, 1, 28, 28), .4), torch.zeros(2))
    loader = torch.utils.data.DataLoader(data, batch_size=2)
    before = [p.clone() for p in model.parameters()]
    train_vae(model, loader, torch.optim.Adam(model.parameters(), lr=.001), epochs=1)
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_linear_regression_direct_projection_handles_rank_loss_and_gradients():
    from libmoon.problem.synthetic.ml_problem import LinearRegreesion

    problem = LinearRegreesion(n_var=10, n_obj=3)
    problem.X, problem.Y = problem.X.double(), problem.Y.double()
    zero = torch.zeros((1, 10), dtype=torch.float64)
    torch.testing.assert_close(problem.evaluate(zero)[0], problem.Y.square().sum(0))
    full_rank = torch.eye(5, 2, dtype=torch.float64).reshape(1, 10).requires_grad_()
    assert torch.autograd.gradcheck(problem.evaluate, (full_rank,))


def test_legacy_linear_regression_projection_matches_independent_least_squares():
    from libmoon.problem.synthetic.ml_problem import LinearRegreesion, NNRegression
    problem = LinearRegreesion(n_var=10, n_obj=3)
    problem.X, problem.Y = problem.X.double(), problem.Y.double()
    weights = torch.linspace(.1, 1.3, 20, dtype=torch.float64).reshape(2, 10)
    actual = problem.evaluate(weights)
    expected = []
    for row in weights:
        design = problem.X @ row.reshape(5, 2)
        fit = torch.linalg.lstsq(design, problem.Y).solution
        expected.append((problem.Y - design @ fit).square().sum(0))
    torch.testing.assert_close(actual, torch.stack(expected), rtol=0, atol=1e-10)
    model = NNRegression()
    x, y = model.generate_data()
    assert x.shape == (40, 5) and y.shape == (40, 2)
    y.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize('state,actions', [(0, 4), (True, 4), (2, False), (2, 0), ([], 4), (2, ['continuous', 1, [0, 4]])])
def test_legacy_policy_rejects_invalid_dimensions(state, actions):
    with pytest.raises(ValueError):
        Policy(state, actions)


@pytest.mark.parametrize('n_var,n_obj', [(1, None), (2, None), (True, None), (3, 3)])
def test_f1_rejects_undefined_groups_or_objective_count(n_var, n_obj):
    with pytest.raises(ValueError):
        F1(n_var, n_obj=n_obj)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_f7_cuda_preserves_objectives_and_gradients(dtype):
    problem = F7()
    inputs = torch.tensor([[.4, -.6], [-.2, .5]], dtype=dtype, requires_grad=True)
    wanted = problem.evaluate(inputs)
    gradient = torch.autograd.grad(wanted.sum(), inputs)[0]
    device_inputs = inputs.detach().to('cuda').requires_grad_(True)
    actual = problem.evaluate(device_inputs)
    device_gradient = torch.autograd.grad(actual.sum(), device_inputs)[0]
    torch.testing.assert_close(actual.cpu(), wanted, rtol=1e-5 if dtype == torch.float32 else 1e-12, atol=1e-6 if dtype == torch.float32 else 1e-12)
    torch.testing.assert_close(device_gradient.cpu(), gradient, rtol=1e-5 if dtype == torch.float32 else 1e-12, atol=1e-6 if dtype == torch.float32 else 1e-12)
