import numpy as np
import pytest
import torch

from libmoon.solver.psl import DOMOO
from libmoon.solver.psl.domoo import _screen, _simplex


def small(**kwargs):
    return DOMOO(
        [[-2.0], [2.0]],
        width=12,
        energy_width=8,
        batch_size=8,
        seed=21,
        surrogate_epochs=3,
        energy_epochs=2,
        langevin_steps=3,
        pretrain_steps=2,
        exploration_steps=2,
        nested_steps=3,
        **kwargs,
    )


X = np.linspace(-1, 1, 10)[:, None]
Y = np.column_stack([(X - 0.5) ** 2, (X + 0.5) ** 2])


def test_offline_replay_and_bounds():
    state = torch.random.get_rng_state().clone()
    a = small().fit(X, Y)
    b = small().fit(X, Y)
    assert torch.equal(state, torch.random.get_rng_state())
    assert len(a.loss_history) == 7 and np.isfinite(a.loss_history).all()
    np.testing.assert_array_equal(a.loss_history, b.loss_history)
    assert len(a.front) < len(X)
    assert np.min(a.last_preferences) >= 0
    np.testing.assert_allclose(a.last_preferences.sum(1), 1.0, atol=1e-6)
    prefs = [[0.0, 1.0], [0.4, 0.6], [1.0, 0.0]]
    predictions = a.predict(prefs)
    assert predictions.shape == (3, 1) and np.all(abs(predictions) <= 2)
    np.testing.assert_array_equal(predictions, b.predict(prefs))
    assert all(not p.requires_grad for p in a.models.parameters())
    result = a.select(4, pool_size=8, generations=3)
    np.testing.assert_array_equal(result["x"], b.select(4, pool_size=8, generations=3)["x"])
    assert len(np.unique(result["x"], axis=0)) == 4
    assert result["y_pred"].shape == (4, 2)
    assert set(result["source"]) <= {"psl", "surrogate"}
    expected = a._objectives(a._unit(result["x"])) * a.scale + a.ideal
    np.testing.assert_allclose(result["y_pred"], expected, atol=1e-6)


def test_offline_external_pool_and_constant_objective():
    fit = small().fit(X, np.column_stack((Y, np.ones(len(Y)))))
    result = fit.select(5, surrogate_candidates=X)
    assert result["x"].shape == (5, 1)
    assert np.isfinite(result["y_pred"]).all()
    with pytest.raises(ValueError, match="bounds"):
        fit.select(1, surrogate_candidates=[[10.0]])
    with pytest.raises(ValueError, match="few distinct"):
        fit.select(3, surrogate_candidates=[[0.0]])


def test_shifted_igd_then_hv():
    front = np.array([[0.4, 0.4]])
    candidates = np.array([[0.4, 0.4], [0.2, 0.2], [0.1, 0.3], [0.9, 0.9]])
    np.testing.assert_array_equal(_screen(front, candidates, 2, 0.0, np.ones(2)), [0, 1])
    np.testing.assert_array_equal(_screen(front, candidates, 2, 0.5, np.ones(2)), [1, 2])


def test_preference_projection_and_energy_calibration():
    torch.testing.assert_close(
        _simplex(torch.tensor([[1.3, -2.0], [0.0, 0.0]])), torch.tensor([[1.0, 0.0], [0.5, 0.5]])
    )
    solver = small(risk_scale=0.8)
    solver.energy = torch.nn.Identity()
    solver.energy_low, solver.energy_high = 1.0, 3.0
    risk = solver._risk(torch.tensor([[1.0], [2.0], [3.0], [4.0]]))
    torch.testing.assert_close(risk[:, 0], torch.tensor([0.8, 0.4, 0.0, 0.0]))


def test_invalid_inputs_and_unfitted_model():
    solver = small()
    with pytest.raises(RuntimeError, match="fit"):
        solver.predict([[1.0, 0.0]])
    with pytest.raises(ValueError, match="paired"):
        solver.fit(X, Y[1:])
    with pytest.raises(ValueError, match="finite"):
        solver.fit(X, np.full_like(Y, np.nan))
    solver.fit(X, Y)
    with pytest.raises(ValueError, match="simplex"):
        solver.predict([[0.2, 0.3]])
    with pytest.raises(ValueError, match="simplex"):
        solver.predict([[1.1, -0.1]])


def test_offline_predictor_preserves_caller_precision():
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        solver = small().fit(X[::-1], Y[::-1])
        assert np.isfinite(solver.predict([[0.5, 0.5]])).all()
        assert torch.get_default_dtype() == torch.float64
    finally:
        torch.set_default_dtype(original)
