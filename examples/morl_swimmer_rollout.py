"""Fixed-interaction Swimmer rollout with saved actions and raw vector returns."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np

from libmoon.problem.morl.swimmer import CONTRACT, make_swimmer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=23)
    parser.add_argument('--episodes', type=int, default=2)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replay', type=Path, help='Verify a previous action/trajectory archive')
    args = parser.parse_args()
    if args.episodes < 1: parser.error('episodes must be positive')
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    expected = np.load(args.replay, allow_pickle=False) if args.replay else None
    rng = np.random.default_rng(args.seed)
    env = make_swimmer()
    arrays = dict(observations=[], actions=[], rewards=[], terminated=[], truncated=[])
    returns = []; started = time.perf_counter()
    try:
        for episode in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + episode)
            assert obs.shape == (8,) and np.isfinite(obs).all()
            total = np.zeros(2)
            for step in range(CONTRACT['max_episode_steps']):
                index = episode * CONTRACT['max_episode_steps'] + step
                action = (expected['actions'][index] if expected is not None
                          else rng.uniform(-1, 1, 2))
                before_x = env.unwrapped.data.qpos[0].copy()
                obs, reward, terminated, truncated, info = env.step(action)
                speed = (env.unwrapped.data.qpos[0] - before_x) / env.unwrapped.dt
                np.testing.assert_allclose(reward, [speed, -np.square(action).sum()], rtol=0, atol=1e-12)
                assert obs.shape == (8,) and np.isfinite(obs).all() and np.isfinite(reward).all()
                assert not terminated and truncated == (step == 499)
                for key, value in [('observations', obs), ('actions', action), ('rewards', reward),
                                   ('terminated', terminated), ('truncated', truncated)]:
                    arrays[key].append(value)
                total += reward
            returns.append(total.tolist())
    finally:
        env.close()
    elapsed = time.perf_counter() - started
    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    replay_equal = None
    if expected is not None:
        for key, value in arrays.items(): np.testing.assert_array_equal(value, expected[key])
        replay_equal = True
    np.savez(args.output/'trajectory.npz', **arrays)
    metadata = dict(contract=CONTRACT, seed=args.seed, episodes=args.episodes,
                    transitions=len(arrays['actions']), elapsed_seconds=elapsed,
                    episode_vector_returns=returns, fresh_process_replay_exact=replay_equal,
                    policy='fixed seeded uniform random actions; no learning',
                    versions={k:importlib.metadata.version(k) for k in ['gymnasium','mujoco','numpy']},
                    trajectory_sha256=hashlib.sha256((args.output/'trajectory.npz').read_bytes()).hexdigest())
    (args.output/'result.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(metadata))


if __name__ == '__main__': main()
