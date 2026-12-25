import numpy as np
import pytest
import torch

from libmoon.model.fair_model import FullyConnected
from libmoon.problem.mtl.objectives import BinaryCrossEntropyLoss, DEOHyperbolicTangentRelaxation
from libmoon.solver.psl.core_psl import BasePSLSolver
from libmoon.util.problems import get_problem


@pytest.mark.integration
@pytest.mark.parametrize("method", ["agg_ls", "agg_tche", "epo", "pmgda"])
def test_pareto_set_learning_on_cpu(method):
    problem = get_problem("ZDT1", n_var=5)
    solver = BasePSLSolver(problem, batch_size=4, device="cpu", epoch=3, solver_name=method)
    before = [p.detach().clone() for p in solver.model.parameters()]
    model, history = solver.solve()
    assert len(history) == 3 and np.isfinite(history).all()
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    result = model(torch.tensor([[0.3, 0.7]]))
    assert result.shape == (1, 5)
    assert ((result >= 0) & (result <= 1)).all()


@pytest.mark.integration
@pytest.mark.parametrize("architecture", ["M1", "M2", "M3", "M4"])
def test_multitask_fairness_minibatch_backward(architecture):
    model = FullyConnected([6], architecture=architecture)
    x = torch.randn(8, 6)
    labels = torch.tensor([0., 1., 1., 0., 1., 0., 0., 1.])
    sensitive = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1])
    logits = model(x)["logits"].squeeze(-1)
    loss = BinaryCrossEntropyLoss()(logits, labels=labels)
    loss += DEOHyperbolicTangentRelaxation()(logits, labels=labels, sensible_attribute=sensitive)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("batch", [1, 4])
def test_weighted_binary_loss_on_cpu(batch):
    logits = torch.zeros(batch, 1, requires_grad=True)
    loss = BinaryCrossEntropyLoss(pos_weight=2)(logits, labels=torch.ones(batch))
    assert loss.item() == pytest.approx(2 * np.log(2))
    loss.backward()
