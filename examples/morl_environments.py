"""List or check the seven named PG-MORL source-task migrations.

Each requested seed runs at most one episode, using the source's own horizon.
Random actions are drawn with a separate seeded generator in actuator bounds.
"""
import argparse
import json
from pathlib import Path
import traceback

import numpy as np

from libmoon.problem.morl.pgmorl import ENVIRONMENTS, environment_contract, make_pgmorl


def snapshot(base):
    """Small real transition fixture for source-contract comparisons."""
    names = ['qpos', 'qvel', 'cinert', 'cvel', 'qfrc_actuator', 'cfrc_ext', 'xpos', 'xipos', 'ctrl']
    return {key: np.asarray(getattr(base.data, key)).copy() for key in names}


def check_environment(name, seed, output):
    env = make_pgmorl(name)
    try:
        observation, _ = env.reset(seed=seed)
        initial_observation = observation.copy()
        initial_state = snapshot(env.unwrapped)
        rng = np.random.default_rng(seed + 100000)
        observations, actions, rewards = [observation.copy()], [], []
        first = {}
        for i in range(env.unwrapped.contract['max_episode_steps']):
            action = rng.uniform(env.action_space.low, env.action_space.high)
            observation, reward, terminated, truncated, info = env.step(action)
            if (not env.observation_space.contains(observation) or not np.isfinite(observation).all()
                    or not env.unwrapped.reward_space.contains(reward) or not np.isfinite(reward).all()):
                raise FloatingPointError('Nonfinite or malformed observation/reward')
            np.testing.assert_array_equal(reward, info['obj'])
            observations.append(observation.copy()); actions.append(action); rewards.append(reward)
            if i == 0:
                first = dict(first_terminated=np.array(terminated), first_scalar=np.array(info['scalar_reward']),
                    first_action=action, **{'before_' + k: v for k, v in initial_state.items()},
                    **{'after_' + k: v for k, v in snapshot(env.unwrapped).items()},
                    init_qpos=env.unwrapped.init_qpos, init_qvel=env.unwrapped.init_qvel,
                    body_mass=env.unwrapped.model.body_mass, torso_id=np.array(env.unwrapped.model.body('torso').id),
                    dt=np.array(env.unwrapped.dt), frame_skip=np.array(env.unwrapped.frame_skip))
            if terminated or truncated: break
        with Path(output).open('xb') as stream:
            np.savez_compressed(stream, observations=np.array(observations), actions=np.array(actions),
                rewards=np.array(rewards), initial_observation=initial_observation, **first)
        return dict(source_task=name, contract=environment_contract(name), seed=seed,
            transitions=len(rewards), terminated=bool(terminated), truncated=bool(truncated),
            vector_return=np.sum(rewards, axis=0).tolist(), finite=True,
            observation_dimension=len(observation), action_dimension=len(action),
            source_task_short_trained=False, formal_policy_set_done=False)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--environment', nargs='+', choices=ENVIRONMENTS, default=list(ENVIRONMENTS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[207, 208])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.list:
        print(json.dumps([environment_contract(n) for n in args.environment], indent=2)); return
    if args.output is None: parser.error('--output is required for checks')
    args.output.mkdir(parents=True, exist_ok=False)
    rows, failures = [], []
    for name in args.environment:
        for seed in args.seeds:
            try:
                row = check_environment(name, seed, args.output / f'{name}-seed{seed}.npz')
                rows.append(row); print(json.dumps(row, allow_nan=False), flush=True)
            except Exception:
                failures.append(dict(source_task=name, seed=seed, traceback=traceback.format_exc()))
    result = dict(status='passed_finite_environment_checks' if not failures else 'failed_environment_checks',
        episodes=rows, failures=failures, total_transitions=sum(r['transitions'] for r in rows),
        formal_training=False, wall_time_limit=None)
    (args.output / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    if failures: raise RuntimeError(f'{len(failures)} finite environment checks failed; see result.json')


if __name__ == '__main__': main()
