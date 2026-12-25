"""Guard state transitions when user data, a checkpoint or a backend is invalid."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from libmoon.solver.gradient.methods.core import cagrad_core, fairgrad_core
from libmoon.solver.gradient.methods.core.cagrad_core import CAGradCore
from libmoon.solver.gradient.methods.core.fairgrad_core import FairGradCore
from libmoon.solver.gradient.methods.core.famo_core import FAMOCore
from libmoon.solver.gradient.methods.core.pcgrad_core import PCGradCore, project_conflicting_gradients
from libmoon.solver.gradient.methods.core.sdmgrad_core import SDMGradCore


@pytest.mark.parametrize("factory, kwargs", [
    (CAGradCore, {"n_tasks": 1}), (CAGradCore, {"alpha": 1.}),
    (CAGradCore, {"rescale": True}), (FairGradCore, {"alpha": 0}),
    (FairGradCore, {"n_tasks": False}), (FAMOCore, {"n_tasks": 0}),
    (FAMOCore, {"w_lr": 0.}), (FAMOCore, {"gamma": np.nan}),
    (SDMGradCore, {"n_tasks": 1}), (SDMGradCore, {"lamda": -1}),
    (SDMGradCore, {"niter": 0}), (SDMGradCore, {"gram_normalization": "sample"}),
    (SDMGradCore, {"core_precision": "float16"}),
])
def test_reject_invalid_task_setup(factory, kwargs):
    with pytest.raises(ValueError):
        factory(**{"n_tasks": 2, **kwargs})


@pytest.mark.parametrize("factory", [CAGradCore, FairGradCore, FAMOCore, SDMGradCore])
def test_counter_and_schema_are_checked_before_state_changes(factory):
    core = factory(2)
    state = core.state_dict()
    for invalid in (dict(updates=True), dict(updates=-1), dict(schema="unknown")):
        with pytest.raises(ValueError):
            core.load_state_dict({**state, **invalid})
        assert core.updates == 0
    core.load_state_dict({**state, "updates": 7})
    assert core.state_dict()["updates"] == 7


@pytest.mark.parametrize("factory", [CAGradCore, FairGradCore, SDMGradCore])
def test_incomplete_loss_vectors_never_advance_training(factory):
    core = factory(2)
    with pytest.raises(ValueError):
        core.backward(torch.ones(1), [])
    assert core.updates == 0


@pytest.mark.parametrize("factory, backend, name", [
    (CAGradCore, cagrad_core, "minimize"),
    (FairGradCore, fairgrad_core, "least_squares"),
])
def test_optimizer_rejects_invalid_status_even_with_plausible_weights(
        monkeypatch, factory, backend, name):
    core = factory(2)
    with pytest.raises(ValueError):
        core.get_gradient(torch.ones(3, 2))
    failed = SimpleNamespace(success=False, x=np.array([.5, .5]), message="iteration limit")
    monkeypatch.setattr(backend, name, lambda *a, **kw: failed)
    with pytest.raises(RuntimeError, match="failed"):
        core.get_gradient(torch.eye(2))
    assert core.updates == 0 and core.last_diagnostics is None


def test_fairgrad_raw_gram_overflow():
    core = FairGradCore(n_tasks=2)
    with pytest.raises(FloatingPointError, match="Gram"):
        core.get_gradient(torch.eye(2) * 1e30)
    assert core.updates == 0


def test_famo_restores_after_pending_step_without_changing_bounds():
    core = FAMOCore(2, max_norm=0.)
    with pytest.raises(ValueError, match="lower bound"):
        core.set_min_losses([1.])
    with pytest.raises(ValueError, match="finite task losses"):
        core.get_weighted_loss(torch.tensor([1., np.nan]))
    parameter = torch.nn.Parameter(torch.tensor([2., 4.]))
    core.backward(parameter.square(), [parameter])
    assert torch.isfinite(parameter.grad).all()
    with pytest.raises(RuntimeError, match="pending"):
        core.set_min_losses([.01, .01])
    core.update(torch.tensor([3., 12.]))
    state = core.state_dict()
    assert state["updates"] == 1
    for malformed in [dict(w=torch.zeros(1)), dict(min_losses=torch.tensor([np.inf, 0.]))]:
        with pytest.raises(ValueError, match="saved task state"):
            core.load_state_dict({**state, **malformed})
        torch.testing.assert_close(core.w, state["w"])
    recovered = FAMOCore(2, max_norm=0.)
    recovered.load_state_dict(state)
    for obj in [core, recovered]:
        obj.get_weighted_loss(torch.tensor([3., 12.]))
        obj.update(torch.tensor([2., 11.]))
    torch.testing.assert_close(core.w, recovered.w, rtol=0., atol=0.)


def test_pcgrad_rejects_bad_orders_overflow_and_corrupt_rng():
    core = PCGradCore(2)
    state = core.state_dict()
    for invalid in (dict(schema="changed"), dict(projection_rng=torch.ones(2))):
        with pytest.raises(ValueError):
            core.load_state_dict({**state, **invalid})
        assert torch.equal(core.state_dict()["projection_rng"], state["projection_rng"])
    with pytest.raises(ValueError):
        core.get_gradient(torch.ones(3))
    with pytest.raises(ValueError):
        PCGradCore(-1)
    for orders in ([[1]], [[1], [0, 0]], [[False], [0]]):
        with pytest.raises(ValueError):
            project_conflicting_gradients(torch.eye(2), orders)
    with pytest.raises(FloatingPointError, match="projection norm"):
        project_conflicting_gradients(torch.eye(2, dtype=torch.float64) * 1.e200, [[1], [0]])
    with pytest.raises(FloatingPointError, match="input dtype"):
        project_conflicting_gradients(torch.full((2, 1), 3.e38), [[1], [0]])


def test_sdmgrad_invalid_sample_does_not_corrupt_saved_simplex():
    core = SDMGradCore(2)
    state = core.state_dict()
    eye = torch.eye(2)
    for batch in ([eye] * 2, [torch.ones(1), eye, eye], [eye, eye.double(), eye]):
        with pytest.raises(ValueError):
            core.get_gradient(batch)
    with pytest.raises(ValueError, match="simplex"):
        core.load_state_dict({**state, "weights": torch.tensor([-.2, 1.2], dtype=torch.float64)})
    assert torch.equal(core.w, state["weights"])
    np.testing.assert_array_equal(core.simplex([.2, .8]), [.2, .8])
    np.testing.assert_allclose(core.simplex([-5., 10.]), [0., 1.])
