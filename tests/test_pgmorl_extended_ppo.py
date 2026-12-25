"""Full state and action-density checks for the added Ant/Walker training routes."""
import importlib.util

import numpy as np
import pytest
import torch

from libmoon.solver.morl.pgmorl_ppo import PGMorlPPO, evaluate_policy


def same_state(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_state(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same_state(x, y) for x, y in zip(a, b))
    return a == b


@pytest.mark.skipif(importlib.util.find_spec('mujoco') is None or importlib.util.find_spec('gymnasium') is None,
                    reason='optional morl extra')
@pytest.mark.parametrize('environment,obs,act', [('MO-Ant-v2', 27, 8), ('MO-Walker2d-v2', 17, 6)])
def test_added_environment_update_restore_and_policy(tmp_path, environment, obs, act):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    trainer = PGMorlPPO(environment, [.5, .5], 230, transition_budget=32,
                       n_envs=1, rollout_steps=16, ppo_epochs=1, minibatch_size=16)
    restored = None
    try:
        assert trainer.model_spec['observation_dimension'] == obs
        assert len(trainer.model_spec['action_low']) == act
        assert trainer.n_obj == 2
        observations = torch.zeros((2, obs))
        latent = torch.linspace(-.7, .7, act).expand(2, -1)
        transformed = torch.distributions.TransformedDistribution(trainer.model.distribution(observations), [
            torch.distributions.transforms.TanhTransform(cache_size=1),
            torch.distributions.transforms.AffineTransform(trainer.model.action_bias, trainer.model.action_scale)])
        torch.testing.assert_close(trainer.model.log_probability(observations, latent),
            transformed.log_prob(trainer.model.action(latent)).sum(-1), atol=2e-6, rtol=2e-5)
        initial = {k:v.clone() for k,v in trainer.model.state_dict().items()}
        trainer.update()
        assert any(not torch.equal(value, initial[key]) for key, value in trainer.model.state_dict().items())
        checkpoint = trainer.save(tmp_path / 'prefix.pt')
        restored = PGMorlPPO.load(checkpoint)
        assert same_state(trainer.state_dict(), restored.state_dict())
        if environment == 'MO-Ant-v2':
            np.testing.assert_array_equal(trainer.envs[0].unwrapped.get_body_com('torso'),
                                          restored.envs[0].unwrapped.get_body_com('torso'))
        trainer.update()
        restored.update()
        a, b = trainer.state_dict(), restored.state_dict()
        for state in (a, b):
            state.pop('history')
        assert same_state(a, b)
        assert trainer.transitions == 32 and trainer.updates == 2 and trainer.optimizer_steps == 2
        with pytest.raises(ValueError, match='budget exhausted'):
            trainer.update()
        policy = trainer.export_policy(tmp_path / 'policy.pt')
        result = evaluate_policy(policy, episodes=1, reset_seed=410230, action_seed=420230)
        assert np.isfinite(result['episode_vector_returns']).all()
        assert result['training_transitions'] == 32 and result['training_updates'] == 0
        assert result['inference_reload']['status'] == 'passed_inference_probes'
    finally:
        trainer.close()
        if restored is not None:
            restored.close()
