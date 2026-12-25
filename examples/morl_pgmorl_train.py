"""Train/resume/evaluate a finite source-task preference PPO policy.

Supports the seven locked source-task migrations, including source Swimmer.
The modern Swimmer route has its
separate morl_swimmer_train.py entry. The matching candidate package is needed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import traceback

import torch

from libmoon.solver.morl.pgmorl_ppo import PGMorlPPO, SUPPORTED_ENVIRONMENTS, evaluate_policy


def equal(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--environment',choices=SUPPORTED_ENVIRONMENTS)
    parser.add_argument('--preference',nargs='+',type=float)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--budget',type=int,help='Total transitions, including every environment worker')
    parser.add_argument('--n-envs',type=int)
    parser.add_argument('--rollout-steps',type=int)
    parser.add_argument('--stop-after',type=int,help='Cumulative transition count at a complete rollout boundary')
    parser.add_argument('--checkpoint-every',type=int,default=128)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--evaluate',type=Path)
    parser.add_argument('--episodes',type=int,default=20)
    parser.add_argument('--eval-mode',choices=['stochastic','mean'],default='stochastic')
    parser.add_argument('--eval-reset-seed',type=int,default=300000)
    parser.add_argument('--eval-action-seed',type=int,default=310000)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.resume and any(v is not None for v in (args.environment,args.preference,args.seed,args.budget,args.n_envs,args.rollout_steps)):
        parser.error('Resume retains environment, preference, seed, budget and rollout configuration')
    if not args.resume and not args.evaluate and (args.environment is None or args.preference is None):
        parser.error('New training requires environment and preference')
    if args.checkpoint_every<1:parser.error('checkpoint-every must be positive')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    args.output.mkdir(parents=True,exist_ok=False)
    trainer=None
    try:
        if args.evaluate:
            result=evaluate_policy(args.evaluate,episodes=args.episodes,reset_seed=args.eval_reset_seed,
                action_seed=args.eval_action_seed,mode=args.eval_mode,device=args.device)
        else:
            trainer=(PGMorlPPO.load(args.resume,device=args.device) if args.resume else PGMorlPPO(
                args.environment,args.preference,209 if args.seed is None else args.seed,device=args.device,
                transition_budget=4096 if args.budget is None else args.budget,
                n_envs=2 if args.n_envs is None else args.n_envs,rollout_steps=256 if args.rollout_steps is None else args.rollout_steps))
            count=trainer.config['n_envs']*trainer.config['rollout_steps']
            target=trainer.config['transition_budget'] if args.stop_after is None else args.stop_after
            if not trainer.transitions<=target<=trainer.config['transition_budget'] or target%count:
                raise ValueError('stop-after must retain the original budget and match a rollout boundary')
            initial=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in trainer.model.state_dict().values())).hexdigest()
            start=dict(pid=os.getpid(),config=trainer.config,model_spec=trainer.model_spec,contract=trainer.contract,
                runtime=trainer.runtime,device=str(trainer.device),initial_transitions=trainer.transitions,
                target_transitions=target,initial_model_sha256=initial,wall_time_limit=None,
                torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads())
            if args.resume:
                state=torch.load(args.resume,map_location='cpu',weights_only=True)
                if not equal(state,trainer.state_dict()):raise AssertionError('Fresh-process full-state load differs')
                start.update(parent_checkpoint=str(args.resume),parent_sha256=hashlib.sha256(args.resume.read_bytes()).hexdigest(),
                    fresh_process_full_state_equal=True)
            (args.output/'START.json').write_text(json.dumps(start,indent=2),encoding='utf-8')
            with (args.output/'updates.jsonl').open('x',encoding='utf-8') as stream:
                index=0
                while trainer.transitions<target:
                    row=trainer.update();index+=1
                    stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
                    if index%args.checkpoint_every==0 or trainer.transitions==target:
                        trainer.save(args.output/f'update-{trainer.updates:04d}.pt')
                    if index==1:
                        changed=initial!=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in trainer.model.state_dict().values())).hexdigest()
                        (args.output/'FIRST_UPDATE.json').write_text(json.dumps(dict(**row,pid=os.getpid(),model_changed=changed)),encoding='utf-8')
                    print(json.dumps(row,allow_nan=False),flush=True)
            trainer.export_policy(args.output/'policy.pt')
            result=dict(status='complete' if trainer.transitions==trainer.config['transition_budget'] else 'paused_at_rollout_boundary',
                config=trainer.config,training_transitions=trainer.transitions,updates=trainer.updates,
                optimizer_steps=trainer.optimizer_steps,wall_time_limit=None,source_task=trainer.config['environment'])
        (args.output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
        print(json.dumps(result,allow_nan=False),flush=True)
    except Exception:
        (args.output/'FAILURE.json').write_text(json.dumps(dict(error=traceback.format_exc())),encoding='utf-8');raise
    finally:
        if trainer is not None:trainer.close()


if __name__=='__main__':main()
