"""Full objective Jacobians against external finite differences on both devices."""
import numpy as np
import pytest
import torch
from pymoo.problems import get_problem

from libmoon.problem.synthetic import dtlz


@pytest.mark.parametrize('number', [1, 2, 3, 4])
@pytest.mark.parametrize('objectives', [3, 5])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_each_objective_gradient_against_external_difference(number, objectives, dtype, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    variables = objectives + 4
    x = np.random.default_rng(912).uniform(.2, .8, (2, variables))
    # DTLZ4's default exponent 100 needs angles near 1 to exercise derivatives,
    # rather than passing predominantly through underflow-sized gradients.
    if number == 4:
        x[:, :objectives - 1] = np.linspace(.96, .995, objectives - 1)
    tensor = torch.tensor(x, dtype=dtype, device=device, requires_grad=True)
    original = tensor.detach().clone()
    # Compare at the exact represented inputs, including float32 rounding.
    x = tensor.detach().cpu().numpy().astype(np.float64)
    reference = get_problem(f'dtlz{number}', n_var=variables, n_obj=objectives)
    problem = getattr(dtlz, f'DTLZ{number}')(n_var=variables, n_obj=objectives)
    output = problem.evaluate(tensor)
    assert output.dtype == dtype and output.device == tensor.device
    tolerance = dict(rtol=4e-3, atol=3e-3) if dtype == torch.float32 else dict(rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(output.detach().cpu().numpy(), reference.evaluate(x), **tolerance)
    numerical = np.empty((2, objectives, variables))
    for coordinate in range(variables):
        delta = np.zeros_like(x)
        delta[:, coordinate] = 1e-6
        numerical[:, :, coordinate] = (reference.evaluate(x + delta) - reference.evaluate(x - delta)) / 2e-6
    gradients = []
    for objective in range(objectives):
        gradient = torch.autograd.grad(output[:, objective].sum(), tensor, retain_graph=True)[0]
        gradients.append(gradient.detach().cpu().numpy())
    np.testing.assert_allclose(np.stack(gradients, axis=1), numerical, **tolerance)
    torch.testing.assert_close(tensor, original, rtol=0, atol=0)
