import numpy as np
import pytest
import torch

from libmoon.util import scalarization as scal
from libmoon.util.prefs import angle2pref, das_dennis, get_prefs, get_x_init, pref2angle
from libmoon.metrics.metrics import (
    adj_matrix, compute_hv, compute_indicators, compute_lmin, compute_spacing, compute_sparsity,
)


@pytest.mark.parametrize("name", ["ls", "tche", "mtche", "soft_tche", "soft_mtche", "aasf", "pnorm", "pbi", "cosmos", "invagg"])
def test_scalarization_numpy_torch_parity_and_gradients(name):
    f = np.array([[0.2, 0.4], [0.7, 0.3]])
    w = np.array([[0.3, 0.7], [0.6, 0.4]])
    fn = getattr(scal, name)
    tensor = torch.tensor(f, requires_grad=True)
    result = fn(tensor, torch.tensor(w))
    expected = fn(f, w)
    assert result.shape == (2,)
    np.testing.assert_allclose(result.detach(), expected, rtol=1e-8, atol=1e-8)
    result.sum().backward()
    assert torch.isfinite(tensor.grad).all()


@pytest.mark.parametrize("tensor", [False, True])
def test_weighted_tchebycheff_known_value_and_reference_shift(tensor):
    f, w = np.array([[2., 3.]]), np.array([[0.8, 0.2]])
    if tensor:
        f, w = torch.tensor(f), torch.tensor(w)
    np.testing.assert_allclose(scal.tche(f, w, z=1), [0.8])
    np.testing.assert_allclose(scal.mtche(f, w, z=1), [10.])


def test_soft_tche_does_not_overflow():
    result = scal.soft_tche(np.array([[10000., 20000.]]), np.array([[0.5, 0.5]]))
    np.testing.assert_allclose(result, [10000.])


@pytest.mark.parametrize("dtype", ["Tensor", "numpy"])
@pytest.mark.parametrize("mode", ["uniform", "random"])
@pytest.mark.parametrize("n_obj", [2, 3])
def test_preferences_are_on_simplex(dtype, mode, n_obj):
    prefs = get_prefs(6, n_obj=n_obj, dtype=dtype, mode=mode)
    assert isinstance(prefs, torch.Tensor if dtype == "Tensor" else np.ndarray)
    assert prefs.shape == (6, n_obj)
    np.testing.assert_allclose(np.asarray(prefs).sum(axis=1), 1, atol=1e-6)
    assert (np.asarray(prefs) >= 0).all()


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("batch", [1, 4])
def test_preference_angle_roundtrip(tensor, batch):
    angle = np.linspace(0.2, 1.2, batch)
    if tensor:
        angle = torch.tensor(angle[:, None])
    pref = angle2pref(angle)
    assert pref.shape == (batch, 2)
    actual = pref2angle(pref)
    np.testing.assert_allclose(np.asarray(actual).reshape(-1), np.asarray(angle).reshape(-1))


def test_initialization_and_das_dennis():
    points = das_dennis(3, 3)
    assert points.shape == (10, 3)
    np.testing.assert_allclose(points.sum(axis=1), 1)
    np.testing.assert_allclose(das_dennis(0, 3), [[1 / 3] * 3])
    x = get_x_init(100, 2, np.array([-2., 3.]), np.array([-1., 5.]))
    assert ((x[:, 0] >= -2) & (x[:, 0] <= -1)).all()
    assert ((x[:, 1] >= 3) & (x[:, 1] <= 5)).all()


def test_metrics_with_known_geometry():
    points = np.array([[0., 1.], [0.5, 0.5], [1., 0.]])
    assert adj_matrix(points).shape == (6,)
    assert compute_lmin(points) == pytest.approx(np.sqrt(0.5))
    assert compute_lmin(torch.tensor(points)).item() == pytest.approx(np.sqrt(0.5))
    # Geometry is tied to an explicit reference, independent of default policy.
    assert compute_hv(points, "ZDT1", ref_point=[1., 1.]) == pytest.approx(0.25)
    assert compute_hv(points, "ZDT1") == pytest.approx(0.69)
    assert compute_spacing(points) == pytest.approx(0)
    assert compute_sparsity(points) == pytest.approx(0.5)
    result = compute_indicators(points, points + 0.01)
    assert len(result) == 9
    assert np.isfinite(list(result.values())).all()
