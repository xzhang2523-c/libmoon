"""Train/resume a fixed-preference Swimmer PPO policy, or evaluate its bundle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import traceback

import torch

from libmoon.solver.morl.ppo import PreferencePPO, evaluate_policy, evaluate_policy_set


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preference', nargs=2, type=float, default=[.5, .5])
    parser.add_argument('--seed', type=int, default=23)
    parser.add_argument('--updates', type=int, default=4, help='Additional complete rollout/PPO updates')
    parser.add_argument('--n-envs', type=int, default=2)
    parser.add_argument('--rollout-steps', type=int, default=128)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--evaluate', type=Path, nargs='+', help='One or more policy bundles')
    parser.add_argument('--eval-episodes', type=int, default=3)
    parser.add_argument('--eval-seed', type=int, default=10023)
    parser.add_argument('--checkpoint-every', type=int, default=1,
                        help='Save every N completed updates and always the final update')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.updates < 1: parser.error('--updates must be positive')
    if args.checkpoint_every < 1: parser.error('--checkpoint-every must be positive')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=False)
    if args.evaluate:
        result = (evaluate_policy(args.evaluate[0], episodes=args.eval_episodes, seed=args.eval_seed, device=args.device)
                  if len(args.evaluate) == 1 else
                  evaluate_policy_set(args.evaluate, episodes=args.eval_episodes, seed=args.eval_seed, device=args.device))
    else:
        trainer = None
        try:
            trainer = (PreferencePPO.load(args.resume, device=args.device) if args.resume else
                PreferencePPO(args.preference, args.seed, device=args.device,
                              n_envs=args.n_envs, rollout_steps=args.rollout_steps))
            initial_model = hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes()
                for v in trainer.model.state_dict().values())).hexdigest()
            start = dict(pid=os.getpid(), config=trainer.config, runtime=trainer.runtime,
                initial_model_sha256=initial_model, device=str(trainer.device),
                initial_transitions=trainer.transitions, initial_updates=trainer.updates,
                additional_updates=args.updates,
                additional_transitions=args.updates*trainer.config['n_envs']*trainer.config['rollout_steps'],
                checkpoint_every=args.checkpoint_every, wall_time_limit=None)
            if args.resume:
                saved = torch.load(args.resume, map_location='cpu', weights_only=True)
                # Check the real fresh-process load before continuing; all saved
                # simulator, RNG, optimizer, partial-episode and counter fields count.
                def equal(a,b):
                    if isinstance(a,torch.Tensor): return isinstance(b,torch.Tensor) and torch.equal(a,b)
                    if isinstance(a,dict): return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
                    if isinstance(a,list): return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
                    return a==b
                if not equal(saved,trainer.state_dict()): raise AssertionError('Fresh-process full-state load differs')
                start.update(parent_checkpoint=str(args.resume),
                    parent_sha256=hashlib.sha256(args.resume.read_bytes()).hexdigest(),
                    fresh_process_full_state_equal=True)
            (args.output/'START.json').write_text(json.dumps(start,indent=2),encoding='utf-8')
            with (args.output/'updates.jsonl').open('x', encoding='utf-8') as log:
                for index in range(args.updates):
                    row = trainer.update(); log.write(json.dumps(row, allow_nan=False)+'\n')
                    log.flush(); os.fsync(log.fileno())
                    if (index+1)%args.checkpoint_every==0 or index+1==args.updates:
                        trainer.save(args.output/f'update-{trainer.updates:04d}.pt')
                    if index==0:
                        (args.output/'FIRST_UPDATE.json').write_text(json.dumps(dict(**row,
                            pid=os.getpid(),model_changed=initial_model!=hashlib.sha256(b''.join(
                                v.detach().cpu().numpy().tobytes() for v in trainer.model.state_dict().values())).hexdigest())),encoding='utf-8')
                    print(json.dumps(row, allow_nan=False), flush=True)
            trainer.export_policy(args.output/'policy.pt')
            result = dict(status='finite_training_complete_pending_scientific_assessment',
                config=trainer.config, training_transitions=trainer.transitions,
                updates=trainer.updates, optimizer_steps=trainer.optimizer_steps,
                runtime=trainer.runtime, wall_time_limit=None, formal_training=False)
        except Exception:
            (args.output/'FAILURE.json').write_text(json.dumps(dict(error=traceback.format_exc())), encoding='utf-8')
            raise
        finally:
            if trainer is not None: trainer.close()
    (args.output/'result.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__': main()
