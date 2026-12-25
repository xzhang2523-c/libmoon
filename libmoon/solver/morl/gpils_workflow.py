"""Continuous-action GPI-LS with iteration-boundary recovery and a cost ledger.

The learner and linear-support selection are the MORL-Baselines implementations.
This wrapper preserves their model-free GPI-LS loop, counts real environment
steps by phase, and saves state at completed outer-iteration boundaries.
"""
from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from libmoon.problem.morl.pgmorl import environment_contract, make_pgmorl
from libmoon.solver.morl.capql_baselines import PREFERENCES, _rng_state, _restore_rng
from libmoon.solver.morl.morl_baselines_adapter import CountedEnv, InteractionLedger


def _freeze(value):
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _freeze(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_freeze(v) for v in value)
    return copy.deepcopy(value)


def _arrays(value):
    if isinstance(value, torch.Tensor):
        return value.cpu().numpy().copy()
    if isinstance(value, dict):
        return {k: _arrays(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_arrays(v) for v in value)
    return copy.deepcopy(value)


def _buffer_state(buffer):
    result = {key: _freeze(value) for key, value in vars(buffer).items() if key != 'tree'}
    if hasattr(buffer, 'tree'):
        result['tree_nodes'] = _freeze(buffer.tree.nodes)
    return result


def _load_buffer(buffer, state):
    for key, value in state.items():
        if key == 'tree_nodes':
            if not hasattr(buffer, 'tree'):
                raise ValueError('Prioritized replay configuration changed')
            buffer.tree.nodes = _arrays(value)
        elif not hasattr(buffer, key):
            raise ValueError(f'Unexpected replay field {key}')
        else:
            setattr(buffer, key, _arrays(value))


def _env_rng(env):
    return {'environment': json.dumps(env.unwrapped.np_random.bit_generator.state),
            'action': json.dumps(env.action_space.np_random.bit_generator.state)}


def _load_env_rng(env, state):
    env.unwrapped.np_random.bit_generator.state = json.loads(state['environment'])
    env.action_space.np_random.bit_generator.state = json.loads(state['action'])


class GPILSTraining:
    """Model-free GPI-LS for the seven LibMOON continuous-control tasks.

    A committed checkpoint is valid after ``run_iteration`` returns. It keeps
    the learner, target policy, optimizers, prioritized replay, linear-support
    state and RNG streams. Mid-iteration interruption returns to the previous
    committed boundary. Training recovery requires the same device type and
    task contract; this is not a cross-platform bitwise guarantee.
    """

    def __init__(self, environment, seed, device='cpu', *, timesteps_per_iteration=10000,
                 selection_episodes=5, net_arch=(256, 256), buffer_size=400000,
                 batch_size=128, learning_starts=100, gradient_updates=20, per=True):
        if environment not in PREFERENCES:
            raise ValueError(f'Unsupported task {environment}')
        if min(timesteps_per_iteration, selection_episodes, buffer_size, batch_size, learning_starts, gradient_updates) < 1:
            raise ValueError('Iteration, evaluation, replay, batch and update counts must be positive')
        if batch_size > buffer_size:
            raise ValueError('Batch size exceeds replay capacity')
        from morl_baselines.multi_policy.gpi_pd.gpi_pd_continuous_action import GPILSContinuousAction
        from morl_baselines.multi_policy.linear_support.linear_support import LinearSupport

        class _GPILSReplayAdapter(GPILSContinuousAction):
            # MORL-Baselines 1.3.0 returns six values from ordinary replay,
            # while its non-PER update expects five. The last value is only
            # an index placeholder; keep the native learning path otherwise.
            def _sample_batch_experiences(self):
                batch = super()._sample_batch_experiences()
                if not self.per and len(batch) == 6:
                    return batch[:5]
                return batch
        self.environment, self.seed, self.device = environment, int(seed), str(device)
        self.config = dict(timesteps_per_iteration=int(timesteps_per_iteration),
                           selection_episodes=int(selection_episodes), net_arch=list(net_arch),
                           buffer_size=int(buffer_size), batch_size=int(batch_size),
                           learning_starts=int(learning_starts), gradient_updates=int(gradient_updates), per=bool(per))
        random.seed(self.seed); np.random.seed(self.seed); torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self.ledger = InteractionLedger()
        self.env = CountedEnv(make_pgmorl(environment), self.ledger, 'training')
        self.selection_env = CountedEnv(make_pgmorl(environment), self.ledger, 'selection')
        self.env.reset(seed=self.seed); self.env.action_space.seed(self.seed)
        self.selection_env.reset(seed=self.seed + 10000); self.selection_env.action_space.seed(self.seed + 10000)
        self.agent = _GPILSReplayAdapter(self.env, seed=self.seed, device=self.device, log=False,
            net_arch=self.config['net_arch'], buffer_size=self.config['buffer_size'], batch_size=self.config['batch_size'],
            learning_starts=self.config['learning_starts'], gradient_updates=self.config['gradient_updates'], per=self.config['per'])
        self.support = LinearSupport(num_objectives=self.env.unwrapped.reward_dim, epsilon=None, verbose=False)
        self.iterations = 0
        self.history = []
        self.ended = False
        self._busy = False
        self._failed = False

    def run_iteration(self):
        """Run one native GPI-LS support-selection/training/evaluation cycle."""
        if self._busy or self._failed:
            raise RuntimeError('The current iteration is not a valid checkpoint boundary')
        if self.ended:
            return None
        from morl_baselines.common.evaluation import policy_evaluation_mo
        self._busy = True
        try:
            agent, support = self.agent, self.support
            agent.set_weight_support(support.get_weight_support())
            was_gpi = agent.use_gpi
            try:
                agent.use_gpi = True
                weight = support.next_weight(algo='gpi-ls', gpi_agent=agent, env=self.selection_env,
                                             rep_eval=self.config['selection_episodes'])
            finally:
                agent.use_gpi = was_gpi
            if weight is None:
                self.ended = True
                return None
            weights = support.get_weight_support() + support.get_corner_weights(top_k=4) + [weight]
            before = self.ledger.snapshot()
            agent.train_iteration(total_timesteps=self.config['timesteps_per_iteration'], weight=weight,
                weight_support=weights, change_weight_every_episode=True, eval_env=self.selection_env,
                reset_num_timesteps=False)
            values = []
            for candidate in weights:
                value = policy_evaluation_mo(agent, self.selection_env, candidate,
                                              rep=self.config['selection_episodes'])[3]
                support.add_solution(value, candidate)
                values.append(np.asarray(value).tolist())
            self.iterations += 1
            entry = dict(iteration=self.iterations, weight=np.asarray(weight).tolist(),
                         selection_weights=[np.asarray(w).tolist() for w in weights],
                         selection_discounted_returns=values, before=before, after=self.ledger.snapshot())
            self.history.append(entry)
            return copy.deepcopy(entry)
        except BaseException:
            self._failed = True
            raise
        finally:
            self._busy = False

    def state_dict(self):
        if self._busy or self._failed:
            raise RuntimeError('Save only after a successful, complete GPI-LS iteration')
        a = self.agent
        return _freeze(dict(schema='libmoon-gpils-iteration-v1', environment=self.environment,
            contract=environment_contract(self.environment), seed=self.seed, device_type=torch.device(self.device).type,
            config=self.config, iterations=self.iterations, history=self.history, ended=self.ended,
            ledger=self.ledger.snapshot(), rng=_rng_state(), agent_rng=json.dumps(a.np_random.bit_generator.state),
            training_env_rng=_env_rng(self.env), selection_env_rng=_env_rng(self.selection_env),
            support=vars(self.support), replay=_buffer_state(a.replay_buffer),
            global_step=a.global_step, num_episodes=a.num_episodes, n_updates=a._n_updates,
            use_gpi=a.use_gpi, weight_support=a.weight_support,
            policy=a.policy.state_dict(), target_policy=a.target_policy.state_dict(),
            q_nets=[x.state_dict() for x in a.q_nets], target_q_nets=[x.state_dict() for x in a.target_q_nets],
            policy_optimizer=a.policy_optim.state_dict(), q_optimizer=a.q_optim.state_dict()))

    def save(self, path):
        path = Path(path)
        temporary = path.with_name(path.name + '.tmp')
        torch.save(self.state_dict(), temporary)
        os.replace(temporary, path)

    def evaluate(self, preferences=None, *, episodes=1, seed_start=300000, use_gpi=True):
        """Evaluate deterministic actions and separately count environment steps.

        Each preference uses the same reset seeds. Unlike the stochastic PPO or
        CAPQL evaluator this policy is deterministic; do not label these as
        sampled policy episodes or pool them without stating that distinction.
        """
        if self._busy or self._failed:
            raise RuntimeError('Evaluate only at a valid iteration boundary')
        if type(episodes) is not int or episodes < 1 or type(seed_start) is not int or seed_start < 0:
            raise ValueError('Positive episode count and nonnegative integer seed required')
        weights = PREFERENCES[self.environment] if preferences is None else preferences
        weights = [np.asarray(w, dtype=np.float32) for w in weights]
        dim = self.env.unwrapped.reward_dim
        if not weights or any(w.shape != (dim,) or not np.isfinite(w).all() or
                              (w < 0).any() or not np.isclose(w.sum(), 1.) for w in weights):
            raise ValueError('Preferences must be nonnegative simplex vectors')
        if use_gpi and not self.agent.weight_support:
            raise ValueError('No GPI weight support is available')
        env = CountedEnv(make_pgmorl(self.environment), self.ledger, 'final_evaluation')
        before = self.ledger.final_evaluation
        original_use_gpi = self.agent.use_gpi
        rng = _rng_state()
        results = []
        try:
            self.agent.use_gpi = bool(use_gpi)
            for weight in weights:
                values = []
                for index in range(episodes):
                    observation, _ = env.reset(seed=seed_start + index)
                    total = np.zeros(dim, dtype=np.float64)
                    steps = 0
                    while True:
                        with torch.inference_mode():
                            action = self.agent.eval(observation, weight)
                        observation, reward, terminated, truncated, _ = env.step(action)
                        total += reward
                        steps += 1
                        if terminated or truncated:
                            break
                    values.append(dict(seed=seed_start + index, returns=total.tolist(), length=steps))
                results.append(dict(preference=weight.tolist(), episodes=values,
                                    mean_return=np.mean([v['returns'] for v in values], axis=0).tolist()))
        finally:
            self.agent.use_gpi = original_use_gpi
            _restore_rng(rng)
            env.close()
        return dict(environment=self.environment, deterministic_policy=True, use_gpi=bool(use_gpi),
                    action_mode='gpi_support' if use_gpi else 'conditional_actor',
                    preferences=results, final_evaluation_interactions=self.ledger.final_evaluation - before,
                    ledger=self.ledger.snapshot())

    @classmethod
    def load(cls, path, device='cpu'):
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state.get('schema') != 'libmoon-gpils-iteration-v1':
            raise ValueError('Unrecognized GPI-LS checkpoint')
        if torch.device(device).type != state['device_type']:
            raise ValueError('Training recovery requires the original device type')
        if environment_contract(state['environment']) != state['contract']:
            raise ValueError('Training recovery requires the original task contract')
        obj = cls(state['environment'], state['seed'], device=device, **state['config'])
        try:
            a = obj.agent
            a.policy.load_state_dict(state['policy']); a.target_policy.load_state_dict(state['target_policy'])
            for net, saved in zip(a.q_nets, state['q_nets']): net.load_state_dict(saved)
            for net, saved in zip(a.target_q_nets, state['target_q_nets']): net.load_state_dict(saved)
            a.policy_optim.load_state_dict(state['policy_optimizer']); a.q_optim.load_state_dict(state['q_optimizer'])
            _load_buffer(a.replay_buffer, state['replay'])
            a.global_step=state['global_step'];a.num_episodes=state['num_episodes'];a._n_updates=state['n_updates']
            a.use_gpi=state['use_gpi'];a.set_weight_support([w.numpy() for w in state['weight_support']])
            a.np_random.bit_generator.state=json.loads(state['agent_rng'])
            obj.support.__dict__.update(_arrays(state['support']))
            for key in ('training','selection','final_evaluation'):
                setattr(obj.ledger,key,state['ledger'][key+'_interactions'])
            obj.iterations=state['iterations'];obj.history=state['history'];obj.ended=state['ended']
            _load_env_rng(obj.env,state['training_env_rng']);_load_env_rng(obj.selection_env,state['selection_env_rng'])
            _restore_rng(state['rng'])
            if obj.ledger.training != a.global_step:
                raise ValueError('GPI-LS training counter does not match the interaction ledger')
            return obj
        except BaseException:
            obj.close()
            raise

    def close(self):
        self.env.close(); self.selection_env.close()


class GPILSPredictor:
    """CPU-portable conditional actor and GPI action selection from a checkpoint."""

    def __init__(self, path, device='cpu'):
        from morl_baselines.multi_policy.gpi_pd.gpi_pd_continuous_action import GPILSContinuousAction
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state.get('schema')!='libmoon-gpils-iteration-v1':
            raise ValueError('Unrecognized GPI-LS checkpoint')
        if environment_contract(state['environment'])!=state['contract']:
            raise ValueError('Inference requires the saved task contract')
        self.environment=state['environment'];self.device=str(device)
        self.env=make_pgmorl(self.environment)
        before=_rng_state()
        try:
            self.agent=GPILSContinuousAction(self.env,seed=state['seed'],device=self.device,log=False,
                net_arch=state['config']['net_arch'],buffer_size=1,batch_size=1,per=False)
            self.agent.policy.load_state_dict(state['policy'])
            for net,saved in zip(self.agent.q_nets,state['q_nets']):net.load_state_dict(saved)
            self.agent.set_weight_support([w.numpy() for w in state['weight_support']])
        finally:
            _restore_rng(before)

    def action(self, observation, preference, *, use_gpi=False):
        w=np.asarray(preference,dtype=np.float32)
        if w.shape!=(self.env.unwrapped.reward_dim,) or not np.isfinite(w).all() or (w<0).any() or not np.isclose(w.sum(),1.):
            raise ValueError('Preference must be a nonnegative simplex vector')
        obs=np.asarray(observation,dtype=np.float32)
        if obs.shape!=self.env.observation_space.shape or not np.isfinite(obs).all():
            raise ValueError('Observation does not match the task')
        if use_gpi and not self.agent.weight_support:
            raise ValueError('No GPI weight support was saved')
        self.agent.use_gpi=bool(use_gpi)
        return self.agent.eval(obs,w)

    def close(self):
        self.env.close()
