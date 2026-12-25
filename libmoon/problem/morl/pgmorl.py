"""Seven PG-MORL source tasks migrated to Gymnasium and MuJoCo 3.

Task names identify the pinned author's reward/reset/termination definitions.
The explicit migration identity distinguishes this backend from mujoco-py.
Source: mit-gfx/PGMORL at 71fd9ac1128ca129de4a7c8725d5f650e329379f.
MIT copyright 2020 MIT Graphics Group; see third_party/PGMORL-LICENSE.txt.
"""
import copy
import hashlib
from pathlib import Path

import numpy as np


SOURCE_COMMIT = '71fd9ac1128ca129de4a7c8725d5f650e329379f'
# name: asset, frame skip, observation size, action size, horizon, objective names
_SPECS = {
    'MO-HalfCheetah-v2': ('half_cheetah', 5, 17, 6, 500, ['capped_speed_plus_alive', 'energy_plus_alive']),
    'MO-Hopper-v2': ('hopper', 5, 11, 3, 500, ['speed_plus_alive_control', 'jump_plus_alive_control']),
    'MO-Swimmer-v2': ('swimmer', 4, 8, 2, 500, ['x_velocity', 'energy_offset']),
    'MO-Ant-v2': ('ant', 5, 27, 8, 500, ['x_velocity_plus_alive_control', 'y_velocity_plus_alive_control']),
    'MO-Walker2d-v2': ('walker2d', 4, 17, 6, 500, ['speed_plus_alive', 'energy_plus_alive']),
    'MO-Humanoid-v2': ('humanoid', 5, 376, 17, 1000, ['speed_plus_alive', 'energy_plus_alive']),
    'MO-Hopper-v3': ('hopper', 5, 11, 3, 500, ['speed_plus_alive', 'jump_plus_alive', 'energy_plus_alive']),
}
ENVIRONMENTS = tuple(_SPECS)
ASSETS = Path(__file__).parent / 'assets' / 'pgmorl'


def environment_contract(name):
    if name not in _SPECS:
        raise ValueError(f'Unknown PG-MORL source task: {name}')
    asset, skip, obs, act, horizon, objectives = _SPECS[name]
    return dict(identity='libmoon.pgmorl_mujoco3.' + name + '.v1', source_task=name,
        source_commit=SOURCE_COMMIT, backend='Gymnasium-1.2.3/MuJoCo-3.3.7',
        reward_direction='maximize', objectives=copy.deepcopy(objectives),
        observation_dimension=obs, action_dimension=act, frame_skip=skip,
        max_episode_steps=horizon, reward_normalization=False,
        observation_normalization=False, evaluation_discount=None,
        reset='uniform_qpos_qvel_0.01' if asset == 'humanoid' else 'deterministic_initial_state',
        legacy_binary_equivalence=False,
        scalar_return_repair='undefined_reward_to_neutral_0' if name == 'MO-Hopper-v3' else None,
        xml_sha256=hashlib.sha256((ASSETS / (asset + '.xml')).read_bytes()).hexdigest())


def make_pgmorl(name):
    """Create one source-defined task with vector reward and a finite TimeLimit.

    The Gymnasium five-item step returns the original ``info['obj']`` vector
    in the reward slot. The original scalar slot is retained in ``info``.
    Optional simulator imports occur only when constructing an environment.
    """
    from gymnasium.envs.mujoco.mujoco_env import MujocoEnv
    from gymnasium.spaces import Box
    from gymnasium.wrappers import TimeLimit

    contract = environment_contract(name)
    asset, skip, obs_dim, act_dim, horizon, _ = _SPECS[name]

    class PGMorlMigration(MujocoEnv):
        metadata = {'render_modes': ['human', 'rgb_array', 'depth_array']}

        def __init__(self):
            self.contract = copy.deepcopy(contract)
            self.reward_dim = len(contract['objectives'])
            self.obj_dim = self.reward_dim
            self.reward_space = Box(-np.inf, np.inf, shape=(self.reward_dim,), dtype=np.float64)
            self.cost_weights = np.ones(self.reward_dim) / self.reward_dim
            super().__init__(str(ASSETS / (asset + '.xml')), skip,
                observation_space=Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float64),
                render_mode=None)
            if self.action_space.shape != (act_dim,):
                raise ValueError('Pinned XML action dimension changed')

        def _get_obs(self):
            data = self.data
            if asset == 'humanoid':
                return np.concatenate([data.qpos.flat[2:], data.qvel.flat,
                    data.cinert.flat, data.cvel.flat, data.qfrc_actuator.flat, data.cfrc_ext.flat])
            start = 2 if asset in ('swimmer', 'ant') else 1
            velocity = np.clip(data.qvel, -10, 10) if asset in ('hopper', 'walker2d') else data.qvel
            return np.concatenate([data.qpos[start:], velocity]).copy()

        def reset_model(self):
            if asset == 'humanoid':
                self.set_state(self.init_qpos + self.np_random.uniform(-.01, .01, self.model.nq),
                               self.init_qvel + self.np_random.uniform(-.01, .01, self.model.nv))
            else:
                self.set_state(self.init_qpos, self.init_qvel)
            return self._get_obs()

        def _mass_center(self):
            return float((self.model.body_mass[:, None] * self.data.xipos).sum(0)[0]
                         / self.model.body_mass.sum())

        def step(self, action):
            action = np.asarray(action, dtype=np.float64)
            if action.shape != (act_dim,) or not np.isfinite(action).all():
                raise ValueError(f'Requires a finite action of shape {(act_dim,)}')
            if asset == 'hopper':
                applied = np.clip(action, [-2., -2., -4.], [2., 2., 4.])
            elif asset == 'humanoid':
                applied = action.copy()  # Original source delegates control limits to MuJoCo.
            else:
                applied = np.clip(action, -1., 1.)
            before = (self._mass_center() if asset == 'humanoid' else
                      self.get_body_com('torso')[:2].copy() if asset == 'ant' else self.data.qpos[0])
            self.do_simulation(applied, self.frame_skip)
            scalar = 0.
            if asset == 'half_cheetah':
                vector = [min(4., (self.data.qpos[0] - before) / self.dt) + 1.,
                          4. - np.square(applied).sum() + 1.]
                terminated = not (abs(self.data.qpos[2]) < np.deg2rad(50))
            elif asset == 'hopper':
                speed = 1.5 * (self.data.qpos[0] - before) / self.dt
                jump = 12. * (self.data.qpos[1] - self.init_qpos[1])
                if name == 'MO-Hopper-v3':
                    vector = [speed + 1., jump + 1., 4. - np.square(applied).sum() + 1.]
                else:
                    others = 1. - 2e-4 * np.square(applied).sum()
                    vector = [speed + others, jump + others]
                state = self.state_vector()
                terminated = not (state[1] > .4 and np.all(np.abs(state[2:6]) < np.deg2rad(90)))
            elif asset == 'swimmer':
                vector = [(self.data.qpos[0] - before) / self.dt, .3 - .15 * np.square(applied).sum()]
                terminated = False
            elif asset == 'ant':
                velocity = (self.get_body_com('torso')[:2] - before) / self.dt
                others = -.5 * np.square(applied).sum() + 1.
                vector = velocity + others
                scalar = float(self.cost_weights @ vector)
                terminated = not np.isfinite(self.state_vector()).all()
            elif asset == 'walker2d':
                vector = [(self.data.qpos[0] - before) / self.dt + 1., 4. - np.square(applied).sum() + 1.]
                height, angle = self.data.qpos[1:3]
                terminated = not (.8 < height < 2. and -1. < angle < 1.)
            else:
                vector = [1.25 * (self._mass_center() - before) / self.dt + 3.,
                          3. - 4. * np.square(self.data.ctrl).sum() + 3.]
                terminated = bool(self.data.qpos[2] < 1. or self.data.qpos[2] > 2.)
            vector = np.asarray(vector, dtype=np.float64)
            return self._get_obs(), vector, bool(terminated), False, dict(obj=vector.copy(),
                scalar_reward=scalar, applied_action=applied.copy(),
                environment_identity=contract['identity'])

    return TimeLimit(PGMorlMigration(), max_episode_steps=horizon)
