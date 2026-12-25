import copy
import importlib.util

import numpy as np
import pytest
import torch

from libmoon.solver.morl.ppo import (PreferencePPO, VectorActorCritic,
                                    clipped_policy_loss, vector_gae, evaluate_policy)


def test_gae_bootstraps_truncation_without_cross_episode_leakage():
    rewards = torch.tensor([[[1., 2.]], [[100., 200.]]])
    values = torch.zeros_like(rewards)
    next_values = torch.tensor([[[3., 4.]], [[7., 8.]]])
    terminated = torch.tensor([[False], [True]])
    ended = torch.tensor([[True], [True]])
    advantage, returns = vector_gae(rewards, values, next_values, terminated, ended, .9, .8)
    torch.testing.assert_close(advantage, torch.tensor([[[3.7, 5.6]], [[100., 200.]]]))
    torch.testing.assert_close(returns, advantage)


def test_scalarization_precedes_clipping_and_tanh_density_is_finite():
    advantage = torch.tensor([[2., -4.]])
    preference = torch.tensor([.5, .5])
    # Mixed signs make clipping before/after scalarization observably different.
    result = clipped_policy_loss(torch.tensor([np.log(1.5)], dtype=torch.float32), advantage, preference, .2)
    torch.testing.assert_close(result, torch.tensor(1.5))
    model = VectorActorCritic()
    latent = torch.tensor([[50., -50.]])
    density = model.log_probability(torch.zeros(1, 8), latent)
    assert torch.isfinite(density).all()
    density.sum().backward()
    assert torch.isfinite(model.log_std.grad).all()


def _equal(a, b):
    if isinstance(a, torch.Tensor): return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict): return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, list): return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    return a == b


simulator = pytest.mark.skipif(importlib.util.find_spec('gymnasium') is None or
                              importlib.util.find_spec('mujoco') is None, reason='optional morl extra')


@simulator
def test_real_simulator_partial_episode_recovery_and_policy_reload(tmp_path):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    original = PreferencePPO((.25, .75), 23, n_envs=1, rollout_steps=256,
                             ppo_epochs=1, minibatch_size=128)
    restored = None
    try:
        before = copy.deepcopy(original.model.state_dict())
        original.update()
        path = original.save(tmp_path/'checkpoint.pt')
        restored = PreferencePPO.load(path)
        assert _equal(original.state_dict(), restored.state_dict())
        original.update(); restored.update()  # crosses the 500-step TimeLimit/reset
        a, b = original.state_dict(), restored.state_dict()
        a.pop('history'); b.pop('history')  # timing is not training state
        assert _equal(a, b)
        assert original.transitions == 512 and original.episodes == 1
        assert any(not torch.equal(before[k], original.model.state_dict()[k]) for k in before)
        policy = original.export_policy(tmp_path/'policy.pt')
        first = evaluate_policy(policy, episodes=1)
        second = evaluate_policy(policy, episodes=1)
        assert first == second and first['transitions'] == 500
        assert _equal(a, {k: v for k, v in original.state_dict().items() if k != 'history'})
        with pytest.raises(FileExistsError): original.save(path)
        original._boundary = False
        with pytest.raises(RuntimeError): original.save(tmp_path/'partial.pt')
    finally:
        original.close()
        if restored is not None: restored.close()
