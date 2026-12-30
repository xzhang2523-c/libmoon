"""Checks for the simultaneous updates and both online-to-batch conversions."""

import math

import pytest
import torch

from libmoon.solver.online import AdaOMDTCH, OMDTCH


@pytest.mark.parametrize("method", [OMDTCH, AdaOMDTCH])
@pytest.mark.parametrize("dual", ["eg", "pgd"])
def test_simultaneous_updates_and_pre_step_output(method, dual):
    x = torch.tensor(2., dtype=torch.float64, requires_grad=True)
    solver = method(x, [0.75, 0.25], lr=0.2, dual_lr=0.2, dual=dual)
    with pytest.raises(RuntimeError):
        solver.solution()
    # Gradients (4, -2), losses (4, 1), weighted scores (3, 0.25).
    solver.step(torch.stack([x.square(), (x - 3).square()]))
    assert x.item() == pytest.approx(1.75)  # uses the OLD uniform dual
    assert solver.solution().item() == 2.
    first = 1 / (1 + math.exp(-0.55)) if dual == "eg" else 0.775
    assert solver.dual_weights.tolist() == pytest.approx([first, 1 - first])
    solver.step(torch.stack([x.square(), (x - 3).square()]))
    assert x.item() == pytest.approx(1.75 - 0.2 * (0.75 * first * 3.5 - 0.25 * (1 - first) * 2.5))
    assert solver.solution().item() == pytest.approx(1.875)
    assert solver.n_steps == 2


def test_archive_split_inheritance_ties_and_detached_snapshots():
    x = torch.tensor(0., dtype=torch.float64, requires_grad=True)
    solver = AdaOMDTCH(x, [1., 0.], lr=2., dual_lr=0.1)
    # Prescribe per-round losses. A zero preference must not erase the
    # second coordinate from dominance tests.
    def observe(position, a, b):
        with torch.no_grad():
            x.fill_(position)
        losses = x * 0 + x.new_tensor([a, b])
        solver.step(losses)
        losses.detach().zero_()  # external reuse must not mutate the archive
        assert sum(solver.archive_weights) == pytest.approx(solver.n_steps)

    observe(1., 1., 4.)
    observe(3., 4., 1.)
    observe(8., 5., 5.)  # split equally across two dominators
    assert solver.archive_weights == (1.5, 1.5)
    assert solver.solution().item() == 2.
    observe(7., 1., 3.)  # inherits the first point's 1.5
    assert solver.archive_weights == (1.5, 2.5)
    assert solver.solution().item() == pytest.approx(5.5)
    observe(9., 1., 1.)  # replaces both survivors
    assert solver.archive_weights == (5.,)
    observe(15., 1., 1.)  # tied objectives, distinct parameters
    assert solver.archive_weights == (5., 1.)
    assert solver.solution().item() == pytest.approx(10.)
    solver.solution().zero_()
    assert solver.solution().item() == pytest.approx(10.)


def test_reference_and_projection_with_three_tasks():
    x = torch.tensor([0., 0.], requires_grad=True)
    solver = OMDTCH(x, [0.5, 0.25, 0.25], lr=10., dual_lr=1., dual="pgd",
                    reference=[-2., -1., 0.], bounds=([-1., -2.], [1., 2.]))
    solver.step(torch.stack([2 * x[0] - 1, 3 * x[0] + 0.2, -6 * x[1] + 12]))
    assert x.tolist() == [-1., 2.]
    assert solver.dual_weights.tolist() == [0., 0., 1.]
    # Shifted scores (0.5, 0.3, 0) now move the dual off the vertex.
    solver.step(x.sum() * 0 + x.new_tensor([-1., 0.2, 0.]))
    assert solver.dual_weights.tolist() == pytest.approx([7 / 30, 1 / 30, 11 / 15], abs=1e-6)


def test_log_domain_exponentiated_gradient_recovers_after_underflow():
    x = torch.tensor(0., requires_grad=True)
    solver = OMDTCH(x, [0.5, 0.5], dual_lr=1.)
    solver.step(x * 0 + torch.tensor([2000., 0.]))
    assert solver.dual_weights.tolist() == [1., 0.]
    solver.step(x * 0 + torch.tensor([0., 2000.]))
    assert solver.dual_weights.tolist() == pytest.approx([0.5, 0.5])


@pytest.mark.parametrize("method", [OMDTCH, AdaOMDTCH])
def test_model_parameters_unused_head_and_existing_grads(method):
    model = torch.nn.Linear(2, 1, dtype=torch.float64)
    extra = torch.nn.Parameter(torch.tensor([1.], dtype=torch.float64))
    params = (*model.parameters(), extra)
    initial = [p.detach().clone() for p in params]
    model.weight.grad = torch.ones_like(model.weight)
    solver = method(iter(params), [0.4, 0.6])
    output = model(torch.tensor([1., -2.], dtype=torch.float64)).squeeze()
    solver.step(torch.stack([output, -output]))
    assert not torch.equal(model.weight, initial[0])
    assert torch.equal(model.weight.grad, torch.ones_like(model.weight))
    assert torch.equal(extra, initial[-1])
    for result, start in zip(solver.solution(), initial, strict=True):
        assert not result.requires_grad
        torch.testing.assert_close(result, start)


@pytest.mark.parametrize("method", [OMDTCH, AdaOMDTCH])
def test_invalid_round_does_not_commit(method):
    x = torch.tensor(0., requires_grad=True)
    solver = method(x, [0.5, 0.5])
    for losses in [x.reshape(1), x * torch.tensor([0., float("nan")]),
                   torch.ones(2, requires_grad=True), torch.ones(2)]:
        with pytest.raises(ValueError):
            solver.step(losses)
    with pytest.raises(FloatingPointError):
        solver.step(torch.stack([x.sqrt(), x]))
    assert solver.n_steps == 0 and x.item() == 0.
    assert solver.dual_weights.tolist() == [0.5, 0.5]


@pytest.mark.parametrize("options", [
    dict(preference=[0.1, 0.2]), dict(preference=[2, -1]), dict(preference=[1]),
    dict(dual="adam"), dict(lr=0), dict(dual_lr=float("inf")), dict(reference=[0.]),
    dict(bounds=(1., 2.)), dict(bounds=(2., -2.)),
])
def test_invalid_configuration(options):
    args = {"preference": [0.5, 0.5], **options}
    with pytest.raises(ValueError):
        OMDTCH(torch.tensor(0., requires_grad=True), **args)


@pytest.mark.parametrize("dual", ["eg", "pgd"])
def test_online_trajectory_matches_batch_on_a_dominated_path(dual):
    xs = [torch.tensor(2., requires_grad=True) for _ in range(2)]
    methods = [method(x, [0.5, 0.5], lr=0.5, dual=dual)
               for x, method in zip(xs, (OMDTCH, AdaOMDTCH))]
    for _ in range(5):
        for x, solver in zip(xs, methods):
            solver.step(torch.stack([x.square(), x.square()]))
        torch.testing.assert_close(xs[0], xs[1])
    assert methods[0].solution().item() == pytest.approx(0.775)
    assert methods[1].solution().item() == pytest.approx(0.125)
    assert methods[1].archive_weights == (5.,)


@pytest.mark.parametrize("method", [OMDTCH, AdaOMDTCH])
@pytest.mark.parametrize("dual", ["eg", "pgd"])
def test_libmoon_vlmop1_tradeoff(method, dual):
    from libmoon.problem.synthetic import VLMOP1

    problem = VLMOP1(n_var=2)
    x = torch.tensor([-0.8, 0.8], dtype=torch.float64, requires_grad=True)
    w = x.new_tensor([0.8, 0.2])
    solver = method(x, w, lr=0.5, dual_lr=1., dual=dual,
                    bounds=(problem.lbound, problem.ubound))
    for _ in range(120):
        solver.step(problem.evaluate(x)[0])
    score = (problem.evaluate(solver.solution())[0] * w).max().item()
    # On the front, f = ((1-t)^2, t^2). The weighted losses meet at t=2/3.
    optimum = 0.2 * (2 / 3) ** 2
    assert optimum - 1e-12 <= score < optimum + 0.01
    assert solver.n_steps == 120
