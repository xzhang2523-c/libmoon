"""Selected PMTL CUDA shape, dtype and host-QP precision contracts."""
import numpy as np
import pytest
import torch

from libmoon.solver.gradient.methods import pmtl_solver


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is not available')
@pytest.mark.parametrize('objectives', [2, 3])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('second_stage', [False, True])
def test_pmtl_cuda_preserves_coefficients_precision_and_stage(monkeypatch, objectives, dtype, second_stage):
    rng = np.random.RandomState(700 + objectives)
    prefs = torch.as_tensor(rng.dirichlet(np.ones(objectives), 5), dtype=dtype)
    jac = torch.as_tensor(rng.normal(size=(5, objectives, objectives + 2)), dtype=dtype)
    values = torch.as_tensor(rng.uniform(.1, 2., size=(5, objectives)), dtype=dtype)
    reference = pmtl_solver.PMTLCore(objectives, objectives + 2, 100, prefs)
    reference.stage1_finish = second_stage
    wanted = reference.get_alpha_array(jac, values, 0)
    previous = torch.get_default_dtype()
    seen = []
    native = pmtl_solver.solve_mgda

    def capture(vectors):
        seen.append(vectors.dtype)
        return native(vectors)

    monkeypatch.setattr(pmtl_solver, 'solve_mgda', capture)
    try:
        torch.set_default_dtype(torch.float32 if dtype == torch.float64 else torch.float64)
        core = pmtl_solver.PMTLCore(objectives, objectives + 2, 100, prefs.to('cuda'))
        core.stage1_finish = second_stage
        weights = core.get_alpha_array(jac.to('cuda'), values.to('cuda'), 0)
        assert weights.device.type == 'cuda' and weights.dtype == dtype
        assert weights.shape == (5, objectives) and torch.isfinite(weights).all()
        assert seen and all(value == dtype for value in seen)
        torch.testing.assert_close(weights.cpu(), wanted, rtol=1e-6, atol=1e-7)
        assert core.stage1_finish == reference.stage1_finish
    finally:
        torch.set_default_dtype(previous)
