"""Independent FP64 equations on the retained FP32 regression inputs."""
import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from libmoon.solver.gradient.methods.core.sdmgrad_core import SDMGradCore


def independent_numpy64(matrices, previous=None):
    zeta, first, second = [value.detach().cpu().numpy().astype(np.float64) for value in matrices]
    gram = first @ second.T
    scale = np.sqrt(.5 * (np.diag(first @ first.T) + np.diag(second @ second.T)) + 1e-4).mean()
    gram = gram / (scale * scale)
    average = gram.mean(axis=1)
    w = np.full(len(zeta), 1 / len(zeta)) if previous is None else previous.copy()
    momentum = None
    for _ in range(20):
        derivative = gram @ w + .3 * average
        momentum = derivative.copy() if momentum is None else .5 * momentum + derivative
        trial = w - 10 * momentum
        ordered = np.sort(trial)[::-1]
        cumulative = np.cumsum(ordered)
        active = np.flatnonzero(ordered * np.arange(1, len(w) + 1) > cumulative - 1)[-1]
        threshold = (cumulative[active] - 1) / (active + 1)
        w = np.maximum(trial - threshold, 0)
    direction = ((zeta.T * w).sum(axis=1) + .3 * zeta.mean(axis=0)) / 1.3 * len(zeta)
    return direction.astype(np.float32), w


def inputs(tasks, seed):
    if tasks == 20 and seed in (0, 1):
        path = Path(__file__).parent / 'fixtures/sdmgrad' / f'precision-m20-seed{seed}.npz'
        with np.load(path, allow_pickle=False) as saved:
            return [torch.from_numpy(saved[key].copy()) for key in ['zeta', 'xi1', 'xi2']]
    generator = torch.Generator().manual_seed(seed)
    torch.rand(tasks, 37, generator=generator)
    base = torch.randn(tasks, 37, generator=generator) * .1
    return [base + .01 * torch.randn(tasks, 37, generator=generator) for _ in range(3)]


@pytest.mark.parametrize('tasks', [2, 3, 20])
@pytest.mark.parametrize('seed', [0, 1, 2])
def test_sdm_float64_core_independent_equations_original_gate(tasks, seed):
    matrices = inputs(tasks, seed)
    expected, weights = independent_numpy64(matrices)
    core = SDMGradCore(tasks)
    actual = core.get_gradient(matrices)
    assert actual.dtype == torch.float32 and core.w.dtype == torch.float64
    np.testing.assert_allclose(actual.numpy(), expected, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(core.w.numpy(), weights, atol=2e-5, rtol=2e-5)


def test_sdm_precision_is_checkpoint_identity_and_restores_complete_weights():
    matrices = inputs(20, 0)
    core = SDMGradCore(20)
    core.get_gradient(matrices)
    restored = SDMGradCore(20)
    restored.load_state_dict(copy.deepcopy(core.state_dict()))
    assert core.state_dict()['schema'] == 'libmoon.sdmgrad.v2'
    for scale in (.8, 1.1):
        changed = [value * scale for value in matrices]
        torch.testing.assert_close(core.get_gradient(changed), restored.get_gradient(changed), atol=0, rtol=0)
        torch.testing.assert_close(core.w, restored.w, atol=0, rtol=0)
    legacy = SDMGradCore(20, core_precision='author_float32')
    assert legacy.state_dict()['schema'] == 'libmoon.sdmgrad.v1'
    with pytest.raises(ValueError, match='configuration'):
        restored.load_state_dict(legacy.state_dict())
    with pytest.raises(ValueError, match='configuration'):
        legacy.load_state_dict(restored.state_dict())


def test_explicit_legacy_precision_retains_source_checkpoint_format():
    legacy = SDMGradCore(2, core_precision='author_float32')
    original = legacy.state_dict()
    assert original['schema'] == 'libmoon.sdmgrad.v1'
    assert original['weights'].dtype == torch.float32
    assert original['config']['identity'] == 'sdmgrad_three_sample_pooled_norm_shared_clip.v1'
    assert 'core_precision' not in original['config']
    restored = SDMGradCore(2, core_precision='author_float32')
    restored.load_state_dict(copy.deepcopy(original))
    matrices = inputs(2, 0)
    torch.testing.assert_close(legacy.get_gradient(matrices), restored.get_gradient(matrices), atol=0, rtol=0)
