"""CAPQL adapter for LibMOON's vector-reward continuous-control tasks.

The learner and its weight sampler come from MORL-Baselines.  This module
provides an explicit, resumable training loop and a common raw-reward
evaluation; it does not reinterpret fixed-preference PPO as CAPQL.
"""
from __future__ import annotations

import copy
import json
import os
import random
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from libmoon.problem.morl.pgmorl import environment_contract, make_pgmorl
from morl_baselines.multi_policy.capql.capql import CAPQL, WeightSamplerAngle


PREFERENCES = {
    "MO-HalfCheetah-v2": [[.1, .9], [.3, .7], [.5, .5], [.7, .3], [.9, .1]],
    "MO-Walker2d-v2": [[.1, .9], [.3, .7], [.5, .5], [.7, .3], [.9, .1]],
    "MO-Ant-v2": [[.1, .9], [.3, .7], [.5, .5], [.7, .3], [.9, .1]],
    "MO-Hopper-v2": [[.1, .9], [.3, .7], [.5, .5], [.7, .3], [.9, .1]],
    "MO-Swimmer-v2": [[.1, .9], [.3, .7], [.5, .5], [.7, .3], [.9, .1]],
    "MO-Humanoid-v2": [[.1, .9], [.3, .7], [.5, .5], [.7, .3], [.9, .1]],
    "MO-Hopper-v3": [[1/3, 1/3, 1/3], [.8, .1, .1], [.1, .8, .1],
                      [.1, .1, .8], [.45, .45, .1], [.45, .1, .45], [.1, .45, .45]],
}
TRAINING_BUDGETS = {"MO-HalfCheetah-v2": 5_242_880, "MO-Hopper-v3": 7_340_032,
                    "MO-Walker2d-v2": 5_242_880, "MO-Ant-v2": 5_242_880,
                    "MO-Hopper-v2": 5_242_880, "MO-Swimmer-v2": 5_242_880,
                    "MO-Humanoid-v2": 5_242_880}


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu(v) for v in value)
    return copy.deepcopy(value)


def _atomic_torch_save(data, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def _rng_state():
    name, keys, pos, has_gauss, cached_gaussian = np.random.get_state()
    return {"python": random.getstate(), "numpy_name": name,
            "numpy_keys": torch.from_numpy(keys.astype(np.int64)), "numpy_pos": pos,
            "numpy_has_gauss": has_gauss, "numpy_cached_gaussian": cached_gaussian,
            "torch_cpu": torch.random.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def _restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state((state["numpy_name"], state["numpy_keys"].numpy().astype(np.uint32),
                         state["numpy_pos"], state["numpy_has_gauss"], state["numpy_cached_gaussian"]))
    torch.random.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


class CAPQLTraining:
    """Train upstream CAPQL on one task and preserve its optimizer and replay.

    Checkpoints are at transition boundaries and include MuJoCo, the replay
    ring, all optimizer state and sampling RNGs. Recovery is only supported on
    the same device type and environment contract.
    """

    def __init__(self, environment, seed, device="cpu"):
        if environment not in PREFERENCES:
            raise ValueError(f"Unsupported task {environment}")
        self.environment = environment
        self.seed = int(seed)
        self.device = str(device)
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self.env = make_pgmorl(environment)
        self.env.action_space.seed(self.seed)
        self.obs, _ = self.env.reset(seed=self.seed)
        self.agent = CAPQL(self.env, log=False, seed=self.seed, device=torch.device(device))
        self.sampler = WeightSamplerAngle(self.env.unwrapped.reward_dim, torch.pi * 22.5 / 180)
        self.interactions = 0
        self.optimizer_updates = 0
        self.episodes = 0

    def step(self):
        a = self.agent
        a.global_step += 1
        w = self.sampler.sample(1).view(-1).to(a.device)
        if a.global_step < a.learning_starts:
            action = self.env.action_space.sample()
        else:
            with torch.no_grad():
                action = a.policy.get_action(torch.as_tensor(self.obs, dtype=torch.float32, device=a.device), w)
                action = action.cpu().numpy()
        next_obs, reward, terminated, truncated, _ = self.env.step(action)
        if not (np.isfinite(next_obs).all() and np.isfinite(reward).all() and np.isfinite(action).all()):
            raise FloatingPointError("Non-finite CAPQL transition")
        a.replay_buffer.push(self.obs, action, w.detach().cpu().numpy(), reward, next_obs, terminated)
        self.interactions += 1
        if a.global_step >= a.learning_starts:
            a.update()
            self.optimizer_updates += 1
        if terminated or truncated:
            self.obs, _ = self.env.reset()
            self.episodes += 1
            a.num_episodes = self.episodes
        else:
            self.obs = next_obs

    def state_dict(self):
        base = self.env.unwrapped
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(base.model, spec))
        mujoco.mj_getState(base.model, base.data, state, spec)
        a = self.agent
        columns = list(zip(*a.replay_buffer.buffer)) if len(a.replay_buffer) else []
        replay = [torch.from_numpy(np.stack(c)) for c in columns]
        saved = {
            "schema": "libmoon-capql-baselines-v1", "environment": self.environment,
            "contract": environment_contract(self.environment), "seed": self.seed,
            "device_type": torch.device(self.device).type, "interactions": self.interactions,
            "optimizer_updates": self.optimizer_updates, "episodes": self.episodes,
            "obs": torch.from_numpy(np.asarray(self.obs).copy()),
            "mujoco_integration": torch.from_numpy(state), "elapsed_steps": self.env._elapsed_steps,
            "env_rng": json.dumps(base.np_random.bit_generator.state),
            "action_rng": json.dumps(self.env.action_space.np_random.bit_generator.state),
            "rng": _rng_state(), "replay": replay, "replay_position": a.replay_buffer.position,
            "policy": a.policy.state_dict(), "policy_optimizer": a.policy_optim.state_dict(),
            "q_nets": [x.state_dict() for x in a.q_nets],
            "target_q_nets": [x.state_dict() for x in a.target_q_nets],
            "q_optimizer": a.q_optim.state_dict(),
        }
        # These rewards read a post-step position cache before advancing MuJoCo.
        # mj_forward reconstructs positions at the integrated qpos instead.
        if self.environment == 'MO-Ant-v2':
            saved['reward_cache'] = {'torso_xpos': torch.from_numpy(base.get_body_com('torso').copy())}
        elif self.environment == 'MO-Humanoid-v2':
            saved['reward_cache'] = {'body_xipos': torch.from_numpy(base.data.xipos.copy())}
        return _cpu(saved)

    def save(self, path):
        _atomic_torch_save(self.state_dict(), path)

    @classmethod
    def load(cls, path, device="cpu"):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["schema"] != "libmoon-capql-baselines-v1":
            raise ValueError("Unrecognized CAPQL checkpoint")
        if torch.device(device).type != state["device_type"]:
            raise ValueError("Training recovery requires the original device type")
        if environment_contract(state["environment"]) != state["contract"]:
            raise ValueError("Training recovery requires the original task contract")
        if state['environment'] in ('MO-Ant-v2','MO-Humanoid-v2') and 'reward_cache' not in state:
            raise ValueError('CAPQL recovery requires the saved reward position cache for this task')
        obj = cls(state["environment"], state["seed"], device=device)
        a = obj.agent
        a.policy.load_state_dict(state["policy"])
        a.policy_optim.load_state_dict(state["policy_optimizer"])
        for net, saved in zip(a.q_nets, state["q_nets"]):
            net.load_state_dict(saved)
        for net, saved in zip(a.target_q_nets, state["target_q_nets"]):
            net.load_state_dict(saved)
        a.q_optim.load_state_dict(state["q_optimizer"])
        if state["replay"]:
            cols = [x.numpy() for x in state["replay"]]
            a.replay_buffer.buffer = [tuple(np.array(c[i], copy=True) for c in cols) for i in range(len(cols[0]))]
        a.replay_buffer.position = state["replay_position"]
        obj.interactions = a.global_step = state["interactions"]
        obj.optimizer_updates = state["optimizer_updates"]
        obj.episodes = a.num_episodes = state["episodes"]
        obj.obs = state["obs"].numpy().copy()
        base = obj.env.unwrapped
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        array = state["mujoco_integration"].numpy()
        mujoco.mj_setState(base.model, base.data, array, spec)
        mujoco.mj_forward(base.model, base.data)
        mujoco.mj_setState(base.model, base.data, array, spec)
        if state['environment'] == 'MO-Ant-v2':
            cache = state['reward_cache'].get('torso_xpos')
            if not isinstance(cache,torch.Tensor) or cache.shape != (3,) or not torch.isfinite(cache).all():
                raise ValueError('Invalid saved Ant reward position cache')
            base.data.body('torso').xpos[:] = cache.numpy()
        elif state['environment'] == 'MO-Humanoid-v2':
            cache = state['reward_cache'].get('body_xipos')
            if not isinstance(cache,torch.Tensor) or tuple(cache.shape) != base.data.xipos.shape or not torch.isfinite(cache).all():
                raise ValueError('Invalid saved Humanoid reward position cache')
            base.data.xipos[:] = cache.numpy()
        base.np_random.bit_generator.state = json.loads(state["env_rng"])
        obj.env.action_space.np_random.bit_generator.state = json.loads(state["action_rng"])
        obj.env._elapsed_steps = state["elapsed_steps"]
        _restore_rng(state["rng"])
        return obj

    def evaluate(self):
        """Evaluate a CPU actor copy without changing the live training state.

        Keep the A2 reset/action seeds, raw rewards, twenty stochastic episodes
        and the separate deterministic episode. Temporary environments and
        sampling RNG are released/restored even if evaluation fails.
        """
        rng = _rng_state()
        env = None
        try:
            policy = copy.deepcopy(self.agent.policy).to("cpu").eval()
            env = make_pgmorl(self.environment)
            return self._evaluate_policy(policy, env)
        finally:
            try:
                if env is not None:
                    env.close()
            finally:
                _restore_rng(rng)

    def _evaluate_policy(self, policy, env):
        results = []
        eval_interactions = 0
        for weights in PREFERENCES[self.environment]:
            episodes = []
            for index in range(21):
                deterministic = index == 20
                obs, _ = env.reset(seed=320000 if deterministic else 300000 + index)
                if not deterministic:
                    torch.manual_seed(310000 + index)
                total = np.zeros(len(weights), dtype=np.float64)
                length = 0
                while True:
                    with torch.no_grad():
                        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                        w_t = torch.as_tensor(weights, dtype=torch.float32).unsqueeze(0)
                        if deterministic:
                            action = policy.get_action(obs_t, w_t)
                        else:
                            action = policy.sample(obs_t, w_t)[0]
                    obs, reward, terminated, truncated, _ = env.step(action.squeeze(0).numpy())
                    total += reward
                    length += 1
                    eval_interactions += 1
                    if terminated or truncated:
                        break
                episodes.append({"deterministic": deterministic, "return": total.tolist(), "length": length})
            results.append({"preference": weights, "episodes": episodes,
                            "mean_stochastic_return": np.mean([x["return"] for x in episodes[:20]], axis=0).tolist()})
        return {"environment": self.environment, "seed": self.seed, "training_interactions": self.interactions,
                "selection_interactions": 0, "final_evaluation_interactions": eval_interactions,
                "total_interactions": self.interactions + eval_interactions, "preferences": results}

    def close(self):
        self.env.close()

