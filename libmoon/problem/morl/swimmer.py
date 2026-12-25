"""Explicit modern Swimmer vector-reward adapter, with optional dependencies.

Reward convention matches the pinned MO-Gymnasium Swimmer-v5 source. This is
not the legacy PG-MORL simulator/reward/reset protocol. Importing the module
does not require Gymnasium; creating an environment does.
"""
import numpy as np


IDENTITY = 'libmoon.swimmer_gymnasium_v5_vector.v1'
CONTRACT = dict(identity=IDENTITY, base_env='Swimmer-v5', reward_direction='maximize',
                objectives=['x_velocity', 'negative_squared_action'],
                max_episode_steps=500, reset_noise_scale=.1, frame_skip=4,
                action_clipping=[-1., 1.], reward_normalization=False,
                observation_normalization=False, evaluation_discount=None,
                legacy_pgmorl_equivalent=False)


def make_swimmer():
    """Create a headless modern environment; CPU MuJoCo, no policy training."""
    import gymnasium as gym
    from gymnasium.spaces import Box

    class VectorSwimmer(gym.Wrapper):
        def __init__(self, env):
            super().__init__(env)
            self.reward_space = Box(-np.inf, np.inf, shape=(2,), dtype=np.float64)
            self.reward_dim = 2

        def step(self, action):
            action = np.asarray(action, dtype=np.float64)
            if action.shape != (2,) or not np.isfinite(action).all():
                raise ValueError('Swimmer requires a finite action of shape (2,)')
            applied = np.clip(action, -1., 1.)
            obs, scalar_reward, terminated, truncated, info = self.env.step(applied)
            vector = np.array([info['x_velocity'], -np.square(applied).sum()], dtype=np.float64)
            info = dict(info, scalar_reward=scalar_reward, applied_action=applied.copy(),
                        environment_identity=IDENTITY)
            return obs, vector, terminated, truncated, info

    base = gym.make('Swimmer-v5', max_episode_steps=500, reset_noise_scale=.1,
                    render_mode=None)
    return VectorSwimmer(base)
