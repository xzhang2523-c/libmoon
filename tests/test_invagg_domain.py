"""InvAgg must reject inadmissible objectives before an optimizer update."""
import numpy as np
import pytest
import torch

from libmoon.util.scalarization import invagg
from libmoon.problem.synthetic.vlmop import VLMOP1
from libmoon.solver.gradient.methods.base_solver import GradAggSolver
from libmoon.solver.psl.core_psl import BasePSLSolver


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
@pytest.mark.parametrize('bad', [1.0, 1.01, float('nan'), float('inf'), -float('inf')])
def test_inadmissible_objectives_fail_explicitly(backend, bad):
    f, w = np.array([[0.2, bad]]), np.array([[0.3, 0.7]])
    if backend == 'torch':
        f, w = torch.tensor(f, requires_grad=True), torch.tensor(w)
    with pytest.raises(ValueError, match='InvAgg.*f < z'):
        invagg(f, w)


@pytest.mark.parametrize('backend', ['numpy', 'torch'])
def test_nondefault_reference_preserves_formula(backend):
    f, w, z = np.array([[2., 2.5]]), np.array([[0.3, 0.7]]), np.array([3., 4.])
    expected = 1 / np.prod((z - f) ** w, axis=1)
    if backend == 'torch':
        f, w, z = torch.tensor(f, requires_grad=True), torch.tensor(w), torch.tensor(z)
        result = invagg(f, w, z)
        result.sum().backward()
        np.testing.assert_allclose(f.grad.numpy(), expected[:, None] * w.numpy() / (z.numpy() - f.detach().numpy()))
        result = result.detach().numpy()
    else:
        result = invagg(f, w, z)
    np.testing.assert_array_equal(result, expected)


def test_valid_domain_gradcheck_and_inputs_unchanged():
    f = torch.tensor([[0.2, 0.4], [0.7, 0.3]], dtype=torch.float64, requires_grad=True)
    w = torch.tensor([[0.3, 0.7], [0.6, 0.4]], dtype=torch.float64)
    before = f.detach().clone()
    assert torch.autograd.gradcheck(lambda value: invagg(value, w), (f,))
    torch.testing.assert_close(f.detach(), before, rtol=0, atol=0)


@pytest.mark.parametrize('family', ['gradient', 'psl'])
def test_domain_failure_precedes_optimizer_step(family, monkeypatch):
    def forbidden_step(*args, **kwargs):
        raise AssertionError('Optimizer must not update parameters for invalid InvAgg inputs')

    monkeypatch.setattr(torch.optim.Adam, 'step', forbidden_step)
    if family == 'gradient':
        initial = torch.ones(2, 2)
        solver = GradAggSolver(VLMOP1(n_var=2), torch.full((2, 2), 0.5), agg_name='invagg', n_epoch=1)
        with pytest.raises(ValueError, match='InvAgg.*f < z'):
            solver.solve(initial)
        torch.testing.assert_close(initial, torch.ones_like(initial), rtol=0, atol=0)
    else:
        class ShiftedVLMOP1(VLMOP1):
            def _evaluate_torch(self, x):
                return super()._evaluate_torch(x) + 2

        solver = BasePSLSolver(ShiftedVLMOP1(n_var=2), batch_size=4, device='cpu', epoch=1,
                              solver_name='agg_invagg')
        with pytest.raises(ValueError, match='InvAgg.*f < z'):
            solver.solve()
