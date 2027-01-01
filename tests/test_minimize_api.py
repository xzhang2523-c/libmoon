"""Stable imports, reproducibility, preference semantics and registered methods."""
import json
import numpy as np
import pytest
import torch

import libmoon as lm


@pytest.mark.parametrize("method", ["LS", "Tche", "STCH", "MGDA", "MGDA-Adam", "EPO",
                                    "PMGDA", "BoxMGDA", "MGDA-Armijo"])
def test_minimize_preserves_inputs_and_roundtrips(method, tmp_path):
    from libmoon.problem.synthetic import ZDT1
    p = lm.problem("ZDT1", n_var=5)
    assert isinstance(p, ZDT1) and isinstance(p, lm.Problem)
    init = torch.tensor([[.2, .4, .4, .35, .25], [.6, .4, .5, .5, .5]], dtype=torch.float64)
    saved = init.clone()
    result = lm.minimize(p, method=method, x_init=init, termination=lm.Termination(3),
                         hv_ref=[1.2, 10.])
    assert isinstance(result, lm.Result)
    assert 0 < result["n_iter"] <= 3
    torch.testing.assert_close(saved, init)
    np.testing.assert_allclose(result.y, p.evaluate(result.x), atol=1e-12)
    metrics = result.metrics()
    assert metrics["hv"] > 0 and ("ray" in metrics) == (method in ("EPO", "PMGDA"))
    if method in ("BoxMGDA", "MGDA-Armijo"):
        assert (result.y <= p.evaluate(saved).numpy() + 1e-12).all()
    path = tmp_path / "result.json"
    lm.Recorder.save(result, path)
    loaded = lm.Recorder.load(path)
    assert loaded.metrics() == metrics
    np.testing.assert_array_equal(loaded.x, result.x)
    with pytest.raises(FileExistsError):
        lm.Recorder.save(result, path)
    if method == "LS":
        from matplotlib import pyplot as plt
        ax = result.plot()
        assert ax.get_xlabel() == "f1"
        plt.close(ax.figure)
        path.write_text(json.dumps({"schema": "invalid"}))
        with pytest.raises(ValueError, match="schema"):
            lm.Recorder.load(path)


def test_seed_and_independent_preferences():
    before = torch.random.get_rng_state()
    p = lm.problem("DTLZ2", n_obj=3, n_var=5)
    a, b = [lm.minimize(p, method="LS", n_solutions=4, seed=44, steps=1) for _ in range(2)]
    torch.testing.assert_close(torch.random.get_rng_state(), before)
    np.testing.assert_array_equal(a.x, b.x)
    np.testing.assert_array_equal(a["preferences"], b["preferences"])
    assert "ray" not in a.metrics()
    assert lm.Benchmark.default_config()["particles"] > 0
    assert lm.minimize(lm.problem("VLMOP2"), steps=0).x.shape[0] == 32
    assert lm.minimize(lm.problem("VLMOP2"), n_solutions=1, steps=0).y.shape == (1, 2)
    with pytest.raises(AttributeError):
        getattr(lm, "unknown_name")


def test_registered_method():
    @lm.register_method("P1TestWeighted")
    class Weighted(lm.GradientMethod):
        preference_type = "scalarization_weight"

        def aggregate(self, jacobian, losses, preferences):
            assert losses.shape == preferences.shape
            return (jacobian * preferences[..., None]).sum(1)

    p = lm.problem("VLMOP2", n_var=3)
    options = dict(n_solutions=2, steps=5, seed=32, dtype=torch.float32,
                   preferences=lm.Preference([[.3, .7], [.6, .4]], "scalarization_weight"))
    a = lm.minimize(p, "P1TestWeighted", **options)
    b = lm.minimize(p, "LS", **options)
    np.testing.assert_allclose(a.x, b.x, atol=1e-6)
    for key in ("mgda", "P1TestWeighted", "MGDAUB", ""):
        with pytest.raises(ValueError):
            lm.register_method(key)(Weighted)
    with pytest.raises(TypeError):
        lm.register_method("wrong")(object)

    class Wrong(Weighted):
        preference_type = "undefined"

    with pytest.raises(ValueError):
        lm.register_method("bad_kind")(Wrong)


def test_armijo_simple_descent_and_stall():
    class Shift:
        independent_rows = True
        n_obj = 2
        n_var = 1
        problem_name = "shift"

        def evaluate(self, x):
            return torch.cat([x.square(), 2*x.square()], dim=1)

    p = Shift()
    result = lm.minimize(p, "MGDA-Armijo", x_init=[[1.]], steps=4, step_size=2.)
    assert result["stop_reason"] == "no_progress"
    assert result.x.item() == 0
    assert result["n_iter"] == 2
    class Unknown(Shift):
        pass
    with pytest.raises(ValueError, match="independent"):
        lm.minimize(Unknown(), "MGDA-Armijo", x_init=[[1.]])
    with pytest.raises(ValueError, match="Armijo"):
        lm.minimize(p, "MGDA-Armijo", step_size=-1., x_init=[[1.]])
    with pytest.raises(ValueError, match="unbounded"):
        lm.minimize(p)
    short = lm.minimize(lm.problem("VLMOP2"), "BoxMGDA", n_solutions=2, steps=2,
                        record_history=False)
    assert "x_history" not in short and "y_history" not in short


@pytest.mark.parametrize("options", [
    dict(method="MGDAUB"), dict(steps=-1), dict(steps=True), dict(tol=-1),
    dict(seed="1"), dict(steps=2, termination=lm.Termination()), dict(record_history=1),
    dict(x_init=[[1., 2.]]), dict(x_init=[[.2, .2]], n_solutions=2),
    dict(x_init=[[float("nan"), .2]]), dict(n_solutions=0), dict(hv_ref=[1.]),
    dict(method="BoxMGDA", tol=.1), dict(method="LS", jacobian_backend="torch_func"),
    dict(preferences=[[.5, .5]]), dict(method="LS", preferences=[[0., 0.]], n_solutions=1),
    dict(method="LS", preferences=lm.Preference([[1., 2.]], "objective_ray")),
    dict(method="EPO", preferences=[[1., 0.]], n_solutions=1),
])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        lm.minimize(lm.problem("VLMOP2", n_var=2), **options)


def test_invalid_problems():
    with pytest.raises(ValueError):
        lm.minimize(object())
    p = lm.problem("ZDT1")
    p.lbound[0] = 5
    with pytest.raises(ValueError):
        lm.minimize(p)
