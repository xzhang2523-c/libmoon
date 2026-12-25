"""Fixed-preference PPO with vector critics for the modern Swimmer contract.

Independent implementation of the PPO clipped objective (Schulman et al.,
arXiv:1707.06347). PG-MORL's pinned vector-return PPO is a design reference,
not an implementation of its prediction-guided population algorithm.
"""
import copy
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from libmoon.problem.morl.swimmer import CONTRACT, make_swimmer


def _cpu(value):
    if isinstance(value, torch.Tensor): return value.detach().cpu().clone()
    if isinstance(value, dict): return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, list): return [_cpu(v) for v in value]
    return copy.deepcopy(value)


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents replacing either a checkpoint or old results.
    with path.open('xb') as stream: torch.save(_cpu(value), stream)
    return path


def _runtime_identity():
    import gymnasium
    asset = Path(gymnasium.__file__).parent/'envs/mujoco/assets/swimmer.xml'
    return dict(versions={k: importlib.metadata.version(k) for k in
                         ('gymnasium', 'mujoco', 'numpy', 'torch')},
                xml_sha256=hashlib.sha256(asset.read_bytes()).hexdigest())


def vector_gae(rewards, values, next_values, terminated, ended, gamma, lam):
    """Bootstrap TimeLimit final observations, never recurse across resets.

    Arrays are T x N x M, masks T x N. True termination has zero bootstrap;
    truncation keeps V(final_obs), while both endings stop the GAE recursion.
    """
    advantages = torch.zeros_like(rewards)
    following = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * (~terminated[t]).unsqueeze(-1) * next_values[t] - values[t]
        following = delta + gamma * lam * (~ended[t]).unsqueeze(-1) * following
        advantages[t] = following
    return advantages, advantages + values


def clipped_policy_loss(log_ratio, vector_advantages, preference, clip):
    # Scalarize advantages first, then apply PPO clipping once per transition.
    advantage = vector_advantages @ preference
    ratio = log_ratio.exp()
    return -torch.minimum(ratio * advantage,
                          ratio.clamp(1-clip, 1+clip) * advantage).mean()


class VectorActorCritic(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(8, hidden), nn.Tanh(),
                                   nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 2))
        self.critic = nn.Sequential(nn.Linear(8, hidden), nn.Tanh(),
                                    nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 2))
        self.log_std = nn.Parameter(torch.full((2,), -.5))

    def distribution(self, observations):
        mean = self.actor(observations)
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))

    def log_probability(self, observations, latent):
        distribution = self.distribution(observations)
        # Stable log(1-tanh(z)^2); the exact squashing transform is recorded.
        correction = 2 * (math.log(2) - latent - nn.functional.softplus(-2*latent))
        return (distribution.log_prob(latent) - correction).sum(-1)


class PreferencePPO:
    """Fixed-preference policy, resumable at completed PPO rollout/update boundaries.

    MuJoCo integration state, elapsed TimeLimit steps, environment RNGs, current
    observations, policy/optimizer and sampler RNG are all retained. Saving in
    a partially collected rollout or partially applied PPO update is rejected.
    """
    def __init__(self, preference=(.5, .5), seed=23, *, device='cpu', n_envs=2,
                 rollout_steps=128, ppo_epochs=4, minibatch_size=64,
                 gamma=.99, gae_lambda=.95, clip=.2, learning_rate=3e-4,
                 value_coefficient=.5, entropy_coefficient=0., max_grad_norm=.5,
                 hidden=64):
        pref = np.asarray(preference, dtype=float)
        if pref.shape != (2,) or not np.isfinite(pref).all() or (pref <= 0).any() or abs(pref.sum()-1)>1e-8:
            raise ValueError('Two positive preference weights summing to one are required')
        for name, v in [('seed', seed), ('n_envs', n_envs), ('rollout_steps', rollout_steps),
                        ('ppo_epochs', ppo_epochs), ('minibatch_size', minibatch_size), ('hidden', hidden)]:
            if type(v) is not int or v < (0 if name == 'seed' else 1): raise ValueError(name)
        if seed >= 2**32 or seed+n_envs >= 2**32: raise ValueError('Seed outside uint32')
        if n_envs*rollout_steps < 2: raise ValueError('Need at least two transitions')
        for v in (gamma, gae_lambda, clip):
            if not np.isfinite(v) or not 0 < v < 1: raise ValueError('Invalid PPO coefficient')
        if not np.isfinite([learning_rate, value_coefficient, entropy_coefficient, max_grad_norm]).all():
            raise ValueError('Nonfinite optimizer coefficient')
        if learning_rate <= 0 or value_coefficient < 0 or entropy_coefficient < 0 or max_grad_norm <= 0:
            raise ValueError('Invalid optimizer coefficient')
        self.device = torch.device(device)
        if self.device.type not in ('cpu', 'cuda'): raise ValueError('CPU or CUDA required')
        self.config = dict(preference=pref.tolist(), seed=seed, n_envs=n_envs,
            rollout_steps=rollout_steps, ppo_epochs=ppo_epochs, minibatch_size=minibatch_size,
            gamma=gamma, gae_lambda=gae_lambda, clip=clip, learning_rate=learning_rate,
            value_coefficient=value_coefficient, entropy_coefficient=entropy_coefficient,
            max_grad_norm=max_grad_norm, hidden=hidden)
        self.runtime = _runtime_identity()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.model = VectorActorCritic(hidden)
        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, eps=1e-5)
        self.generator = torch.Generator(device='cpu').manual_seed(seed)
        self.preference = torch.tensor(pref, dtype=torch.float32, device=self.device)
        self.envs = [make_swimmer() for _ in range(n_envs)]
        self.observations = np.stack([e.reset(seed=seed+i)[0] for i, e in enumerate(self.envs)])
        self.updates = self.transitions = self.optimizer_steps = self.episodes = 0
        self.partial_returns = np.zeros((n_envs, 2))
        self.history = []
        self._boundary = True

    def _tensor(self, a): return torch.as_tensor(a, dtype=torch.float32, device=self.device)

    def update(self):
        if not self._boundary: raise RuntimeError('Restore a complete checkpoint after an interrupted update')
        self._boundary = False
        config = self.config
        observations, latents, log_probs, values, next_values, rewards, terminals, endings = ([] for _ in range(8))
        completed_returns = []
        environment_seconds = 0.
        if self.device.type == 'cuda': torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with torch.no_grad():
            for _ in range(config['rollout_steps']):
                obs = self._tensor(self.observations)
                distribution = self.model.distribution(obs)
                noise = torch.randn((len(self.envs), 2), generator=self.generator).to(self.device)
                latent = distribution.mean + distribution.scale * noise
                actions = latent.tanh().cpu().numpy()
                environment_started = time.perf_counter()
                outputs = [env.step(action) for env, action in zip(self.envs, actions)]
                environment_seconds += time.perf_counter() - environment_started
                final_observations = np.stack([x[0] for x in outputs])
                reward = np.stack([x[1] for x in outputs])
                terminated = np.asarray([x[2] for x in outputs])
                ended = terminated | np.asarray([x[3] for x in outputs])
                observations.append(obs); latents.append(latent)
                log_probs.append(self.model.log_probability(obs, latent))
                values.append(self.model.critic(obs)); next_values.append(self.model.critic(self._tensor(final_observations)))
                rewards.append(self._tensor(reward))
                terminals.append(torch.as_tensor(terminated, device=self.device))
                endings.append(torch.as_tensor(ended, device=self.device))
                self.partial_returns += reward
                self.observations = final_observations
                for i in np.flatnonzero(ended):
                    completed_returns.append(self.partial_returns[i].tolist())
                    self.partial_returns[i] = 0
                    self.episodes += 1
                    environment_started = time.perf_counter()
                    self.observations[i] = self.envs[i].reset()[0]
                    environment_seconds += time.perf_counter() - environment_started
        if self.device.type == 'cuda': torch.cuda.synchronize(self.device)
        sampling_seconds = time.perf_counter()-started
        started = time.perf_counter()
        advantages, returns = vector_gae(torch.stack(rewards), torch.stack(values),
            torch.stack(next_values), torch.stack(terminals), torch.stack(endings),
            config['gamma'], config['gae_lambda'])
        # Normalize the scalarized advantage. This differs explicitly from
        # normalizing each objective separately before scalarization.
        flat_adv = advantages.reshape(-1, 2)
        scalar = flat_adv @ self.preference
        scalar = (scalar-scalar.mean())/(scalar.std(unbiased=False)+1e-8)
        obs = torch.stack(observations).reshape(-1, 8)
        latent = torch.stack(latents).reshape(-1, 2)
        old_logs = torch.stack(log_probs).reshape(-1)
        targets = returns.reshape(-1, 2)
        if self.device.type == 'cuda': torch.cuda.synchronize(self.device)
        advantage_seconds = time.perf_counter() - started
        start_optimizer_steps = self.optimizer_steps
        losses = []
        started = time.perf_counter()
        for _ in range(config['ppo_epochs']):
            order = torch.randperm(len(obs), generator=self.generator).to(self.device)
            for indices in order.split(config['minibatch_size']):
                log_ratio = self.model.log_probability(obs[indices], latent[indices])-old_logs[indices]
                policy_loss = clipped_policy_loss(log_ratio, scalar[indices, None],
                    scalar.new_ones(1), config['clip'])
                value_loss = .5*(self.model.critic(obs[indices])-targets[indices]).square().mean()
                # Analytic latent-Normal entropy regularizer, not the entropy
                # of the squashed action distribution. Default coefficient 0.
                entropy = self.model.distribution(obs[indices]).entropy().sum(-1).mean()
                total = policy_loss + config['value_coefficient']*value_loss - config['entropy_coefficient']*entropy
                if not torch.isfinite(total): raise FloatingPointError('Nonfinite PPO objective')
                self.optimizer.zero_grad(set_to_none=True); total.backward()
                norm = nn.utils.clip_grad_norm_(self.model.parameters(), config['max_grad_norm'])
                if not torch.isfinite(norm): raise FloatingPointError('Nonfinite PPO gradient')
                self.optimizer.step(); self.optimizer_steps += 1
                losses.append([float(policy_loss.detach()), float(value_loss.detach())])
        if self.device.type == 'cuda': torch.cuda.synchronize(self.device)
        optimization_seconds = time.perf_counter()-started
        if any(not torch.isfinite(p).all() for p in self.model.parameters()): raise FloatingPointError('Nonfinite PPO model')
        self.updates += 1; self.transitions += config['rollout_steps']*len(self.envs)
        row = dict(update=self.updates, transitions=self.transitions,
            optimizer_steps=self.optimizer_steps, new_optimizer_steps=self.optimizer_steps-start_optimizer_steps,
            completed_episodes=self.episodes, episode_vector_returns=completed_returns,
            mean_step_vector_reward=torch.stack(rewards).mean((0, 1)).cpu().tolist(),
            policy_loss=float(np.mean(losses, axis=0)[0]), value_loss=float(np.mean(losses, axis=0)[1]),
            sampling_seconds=sampling_seconds, optimization_seconds=optimization_seconds,
            environment_seconds=environment_seconds,
            rollout_inference_and_bookkeeping_seconds=sampling_seconds-environment_seconds,
            advantage_seconds=advantage_seconds,
            device=str(self.device), preference=config['preference'])
        self.history.append(row); self._boundary = True
        return row

    def state_dict(self):
        if not self._boundary: raise RuntimeError('Checkpoint requires a complete PPO update boundary')
        import mujoco
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        environments = []
        for env in self.envs:
            base = env.unwrapped
            state = np.empty(mujoco.mj_stateSize(base.model, spec))
            mujoco.mj_getState(base.model, base.data, state, spec)
            wrapper = env
            while '_elapsed_steps' not in vars(wrapper): wrapper = wrapper.env
            environments.append(dict(integration=torch.from_numpy(state), elapsed_steps=wrapper._elapsed_steps,
                rng=json.dumps(base.np_random.bit_generator.state, sort_keys=True)))
        return _cpu(dict(schema='libmoon.swimmer.preference_ppo.epoch.v1', config=self.config,
            contract=CONTRACT, runtime=self.runtime, device_type=self.device.type,
            model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
            sampler_rng=self.generator.get_state(), environments=environments,
            observations=torch.from_numpy(self.observations.copy()),
            partial_returns=torch.from_numpy(self.partial_returns.copy()),
            updates=self.updates, transitions=self.transitions,
            optimizer_steps=self.optimizer_steps, episodes=self.episodes, history=self.history))

    def save(self, path): return _save(path, self.state_dict())

    @classmethod
    def load(cls, path, *, device='cpu'):
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state.get('schema') != 'libmoon.swimmer.preference_ppo.epoch.v1' or state.get('contract') != CONTRACT:
            raise ValueError('Unknown policy training checkpoint/contract')
        obj = cls(**state['config'], device=device)
        try:
            if state['runtime'] != obj.runtime or state['device_type'] != obj.device.type:
                raise ValueError('Training recovery requires the same backend and dependency identity')
            obj.model.load_state_dict(state['model']); obj.optimizer.load_state_dict(state['optimizer'])
            obj.generator.set_state(state['sampler_rng'])
            import mujoco
            spec = mujoco.mjtState.mjSTATE_INTEGRATION
            if len(state['environments']) != len(obj.envs): raise ValueError('Environment count mismatch')
            for env, saved in zip(obj.envs, state['environments']):
                base = env.unwrapped; array = saved['integration'].numpy()
                mujoco.mj_setState(base.model, base.data, array, spec)
                mujoco.mj_forward(base.model, base.data)
                # Restore warm-start/integration fields modified by mj_forward;
                # derived position/velocity caches have now been rebuilt.
                mujoco.mj_setState(base.model, base.data, array, spec)
                base.np_random.bit_generator.state = json.loads(saved['rng'])
                wrapper = env
                while '_elapsed_steps' not in vars(wrapper): wrapper = wrapper.env
                wrapper._elapsed_steps = saved['elapsed_steps']
            obj.observations = state['observations'].numpy().copy()
            obj.partial_returns = state['partial_returns'].numpy().copy()
            for key in ('updates', 'transitions', 'optimizer_steps', 'episodes', 'history'):
                setattr(obj, key, copy.deepcopy(state[key]))
            return obj
        except Exception:
            obj.close(); raise

    def export_policy(self, path):
        if not self._boundary: raise RuntimeError('Policy export requires a complete update')
        return _save(path, dict(schema='libmoon.swimmer.policy.v1', contract=CONTRACT,
            config=self.config, runtime=self.runtime, model=self.model.state_dict(),
            transitions=self.transitions, updates=self.updates))

    def close(self):
        for env in self.envs: env.close()


def evaluate_policy(path, *, episodes=3, seed=10023, device='cpu'):
    """Fresh environment, deterministic tanh(mean) actions, raw vector returns.

    Evaluation has its own reset seeds; it does not update the policy, training
    optimizer, simulator state or training RNG.
    """
    if type(episodes) is not int or episodes < 1: raise ValueError('Positive episode count required')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('schema') != 'libmoon.swimmer.policy.v1' or state.get('contract') != CONTRACT:
        raise ValueError('Unknown policy bundle')
    runtime = _runtime_identity()
    for key in ('gymnasium', 'mujoco', 'numpy'):
        if runtime['versions'][key] != state['runtime']['versions'][key]: raise ValueError('Simulator version mismatch')
    if runtime['xml_sha256'] != state['runtime']['xml_sha256']: raise ValueError('XML mismatch')
    with torch.random.fork_rng(devices=[]): model = VectorActorCritic(state['config']['hidden']).to(device)
    model.load_state_dict(state['model']); model.eval()
    env = make_swimmer(); returns = []; transitions = 0
    try:
        with torch.inference_mode():
            for episode in range(episodes):
                obs, _ = env.reset(seed=seed+episode); total = np.zeros(2)
                for _ in range(CONTRACT['max_episode_steps']):
                    action = model.actor(torch.as_tensor(obs, dtype=torch.float32, device=device)).tanh().cpu().numpy()
                    obs, reward, terminated, truncated, _ = env.step(action)
                    total += reward; transitions += 1
                    if terminated or truncated: break
                returns.append(total.tolist())
    finally: env.close()
    vectors = np.asarray(returns)
    return dict(environment=CONTRACT['identity'], preference=state['config']['preference'],
        episodes=episodes, seed=seed, transitions=transitions, episode_vector_returns=returns,
        mean_vector_return=vectors.mean(0).tolist(), evaluation_discount=None,
        action_rule='tanh(mean)', training_transitions=state['transitions'], device=str(device),
        performance_claim=False)


def evaluate_policy_set(paths, *, episodes=3, seed=10023, device='cpu'):
    """Evaluate distinct preference policies on a common evaluation seed list.

    Report mean vector returns and their maximization nondominated subset.
    No HV is produced without an independently specified reference point.
    Evaluation episodes are repetitions, not independent training seeds.
    """
    paths = list(paths)
    if not paths: raise ValueError('At least one policy is required')
    results = [evaluate_policy(p, episodes=episodes, seed=seed, device=device) for p in paths]
    means = np.asarray([r['mean_vector_return'] for r in results])
    nondominated = [i for i, row in enumerate(means)
        if not np.any(np.all(means >= row, axis=1) & np.any(means > row, axis=1))]
    return dict(policies=results, mean_vector_returns=means.tolist(),
        nondominated_indices=nondominated, reward_direction='maximize',
        evaluation_seed_list=list(range(seed, seed+episodes)),
        total_evaluation_transitions=sum(r['transitions'] for r in results),
        hypervolume=None, reference_point=None, performance_claim=False)
