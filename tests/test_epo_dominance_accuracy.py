"""Backend accuracy on three saved, nearly singular dominance LPs."""
from pathlib import Path

import numpy as np
import pytest
import torch

from libmoon.solver.gradient.methods.epo_solver import EPOCore


@pytest.mark.parametrize('case', range(7))
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_saved_dominance_solution_matches_independent_vertex(case, device):
    fixture = Path(__file__).parent / 'fixtures/epo_dominance_accuracy/saved-states.npz'
    with np.load(fixture, allow_pickle=False) as data:
        values = {key: data[f'{case}_{key}'] for key in
                  ('jacobian', 'losses', 'preference', 'a', 'b', 'c', 'optimum')}
    j, f, p = (values[key] for key in ('jacobian', 'losses', 'preference'))
    core = EPOCore(j.shape[1], torch.tensor(p[None], dtype=torch.float64, device=device))
    jacobian = torch.tensor(j, dtype=torch.float64, device=device)
    losses = torch.tensor(f, dtype=torch.float64, device=device)
    result = core.get_alpha(jacobian, losses, 0)
    assert result.device == jacobian.device and result.dtype == jacobian.dtype
    alpha = result.cpu().numpy()
    lp = core.epo_lp_arr[0]
    assert lp.last_move == 'dom' and lp.last_status == 'optimal'
    assert lp.fallback_count == 0
    assert alpha.min() >= -1e-9 and abs(alpha.sum() - 1) <= 1e-9
    assert np.max(values['a'] @ alpha - values['b']) <= 1e-9
    # This 1e-7 gate is unchanged from the independent frozen-state audit.
    # Targets use 100-digit feasible vertices or strict independent HiGHS,
    # not a default-tolerance backend's infeasible apparent optimum.
    assert abs(values['c'] @ alpha - float(values['optimum'])) <= 1e-7
