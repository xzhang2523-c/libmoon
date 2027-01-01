"""Explicit-gradient references for the streaming training interface."""
import pytest
import torch

import libmoon as lm
from libmoon.solver.gradient.methods.core.mgda_core import solve_mgda


@pytest.mark.parametrize("method", ["MGDA", "MGDAUB", "LS"])
@pytest.mark.parametrize("m", [1, 2, 4])
def test_training_matches_materialized_reference(method, m):
    # A non-isometric representation makes MGDA and MGDAUB different.
    w = torch.tensor([.7, -.2, .3], dtype=torch.float64, requires_grad=True)
    head = torch.tensor(.4, dtype=w.dtype, requires_grad=True)
    idle = torch.tensor(1., requires_grad=True)
    frozen = torch.tensor(2.)
    z = w * w.new_tensor([1., 2., 4.])
    values = [z[0]**2, (z[1] + 1)**2 + head**2, z.sum(), (z[2] - head)**2][:m]
    losses = torch.stack(values)
    targets = (z,) if method == "MGDAUB" else (w, head)
    jac = torch.stack([torch.cat([a.flatten() for a in torch.autograd.grad(
        loss, targets, retain_graph=True, allow_unused=True, materialize_grads=True)])
        for loss in losses])
    expected = solve_mgda(jac) if method != "LS" else torch.ones_like(losses) / m
    grads = torch.autograd.grad(losses, (w, head), expected, retain_graph=True, allow_unused=True)
    w.grad = torch.ones_like(w)
    alpha = lm.backward(values, parameters=iter([w, head, idle, frozen]), method=method,
                        representation=z if method == "MGDAUB" else None)
    torch.testing.assert_close(alpha, expected, atol=1e-8, rtol=1e-7)
    torch.testing.assert_close(w.grad, grads[0] + 1)
    torch.testing.assert_close(head.grad, grads[1])
    assert not alpha.requires_grad and idle.grad is None and frozen.grad is None


def test_weighted_backward_accumulation_and_optimizer():
    w = torch.nn.Parameter(torch.tensor([1., 2.]))
    opt = torch.optim.SGD([w], lr=.1)
    assert isinstance(opt, lm.Optimizer)
    losses = w.square()
    for again in (True, False):
        lm.backward(losses, parameters=[w], method="LS", weights=[.25, .75], retain_graph=again)
    opt.step()
    torch.testing.assert_close(w.detach(), torch.tensor([.9, 1.4]))


def test_training_validation_and_unchanged_grads():
    w = torch.tensor([2., 3.], requires_grad=True)
    w.grad = torch.ones_like(w)
    other = w.detach().requires_grad_()
    for kw in (dict(method="x"), dict(method="MGDAUB"),
               dict(method="MGDAUB", representation=w.detach()),
               dict(method="LS", weights=[1., -1.]), dict(weights=[.5, .5])):
        with pytest.raises(ValueError):
            lm.backward(w.square(), parameters=[w], **kw)
    for selected in ([], [w, w], [w * 2], [other]):
        with pytest.raises(ValueError):
            lm.backward(w.square(), parameters=selected)
    with pytest.raises(ValueError):
        lm.backward(w.detach(), parameters=[w])
    with pytest.raises(ValueError, match="disconnected"):
        lm.backward(other.square(), parameters=[w], method="LS")
    for method in ("MGDA", "LS"):
        with pytest.raises(FloatingPointError):
            lm.backward((w - w.detach()).sqrt(), parameters=[w], method=method)
    torch.testing.assert_close(w.grad, torch.ones_like(w))


def test_zero_loss_gradient_and_extreme_scale():
    for scale in (1e-30, 1e30):
        w = torch.ones(2, requires_grad=True)
        alpha = lm.backward(w * scale, parameters=[w])
        torch.testing.assert_close(alpha, torch.full_like(w, .5))
    w = torch.ones(2, requires_grad=True)
    alpha = lm.backward(w * 0., parameters=[w])
    torch.testing.assert_close(w.grad, torch.zeros_like(w))
    assert torch.isfinite(alpha).all() and alpha.sum() == 1
