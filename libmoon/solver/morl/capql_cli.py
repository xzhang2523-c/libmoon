"""Run the MORL-Baselines CAPQL adapter with transition-count checkpoints."""
import argparse
import json
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from libmoon.solver.morl.capql_baselines import CAPQLTraining, TRAINING_BUDGETS


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def now():
    return datetime.now(timezone.utc).isoformat()


def run(args):
    if args.budget is not None and args.budget <= 0:
        raise ValueError('Training budget must be positive')
    torch.set_num_threads(1)
    run_dir = Path(args.output)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "checkpoint-latest.pt"
    if args.resume:
        trainer = CAPQLTraining.load(checkpoint, device=args.device)
        if trainer.environment != args.environment or trainer.seed != args.seed:
            trainer.close()
            raise ValueError("Checkpoint task or seed does not match request")
    else:
        if (run_dir / "status.json").exists() or checkpoint.exists():
            raise FileExistsError("Run directory already contains evidence; use a new directory or --resume")
        trainer = CAPQLTraining(args.environment, args.seed, device=args.device)
    budget = TRAINING_BUDGETS[args.environment] if args.budget is None else args.budget
    start_step = trainer.interactions
    started = time.perf_counter()
    status = dict(method="CAPQL", environment=args.environment, seed=args.seed,
                  device=args.device, training_budget=budget, started_utc=now(), state="running")
    write_json(run_dir / "status.json", status)
    try:
        while trainer.interactions < budget:
            trainer.step()
            step = trainer.interactions
            # Optimizer-update and progress observations, with no time-based kill.
            if step == 1000 or step % 1000 == 0 or step == budget:
                if args.device == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                status.update(observed_utc=now(), interactions=step,
                              optimizer_updates=trainer.optimizer_updates, episodes=trainer.episodes,
                              segment_elapsed_seconds=elapsed,
                              segment_interactions_per_second=(step - start_step) / max(elapsed, 1e-12))
                write_json(run_dir / "status.json", status)
                print(json.dumps(status, ensure_ascii=False), flush=True)
            if step == 2000 or step % 100000 == 0 or step == budget:
                trainer.save(checkpoint)
        for param in trainer.agent.policy.parameters():
            if not torch.isfinite(param).all():
                raise FloatingPointError("Final policy contains non-finite values")
        torch.save({"schema": "libmoon-capql-policy-v1", "environment": args.environment,
                    "seed": args.seed, "policy": {k: v.detach().cpu() for k, v in trainer.agent.policy.state_dict().items()}},
                   run_dir / "policy.pt")
        status.update(state="evaluating", observed_utc=now())
        write_json(run_dir / "status.json", status)
        result = trainer.evaluate()
        write_json(run_dir / "evaluation.json", result)
        status.update(state="completed", observed_utc=now(), training_interactions=trainer.interactions,
                      selection_interactions=result["selection_interactions"],
                      final_evaluation_interactions=result["final_evaluation_interactions"],
                      total_interactions=result["total_interactions"])
        write_json(run_dir / "status.json", status)
    except BaseException as exc:
        status.update(state="failed", observed_utc=now(), interactions=trainer.interactions,
                      optimizer_updates=trainer.optimizer_updates, exception=repr(exc))
        write_json(run_dir / "status.json", status)
        with (run_dir / "failure.txt").open("a", encoding="utf-8") as handle:
            handle.write(traceback.format_exc() + "\n")
        raise
    finally:
        trainer.close()


def probe(args):
    """Check continuation once, and time actual upstream updates on both devices."""
    import random
    torch.set_num_threads(1)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    trainer = CAPQLTraining(args.environment, args.seed, device="cpu")
    for _ in range(1020):
        trainer.step()
    trainer.save(out / "probe-checkpoint.pt")
    for _ in range(4):
        trainer.step()
    expected = {k: v.detach().clone() for k, v in trainer.agent.policy.state_dict().items()}
    expected_obs = np.asarray(trainer.obs).copy()
    reloaded = CAPQLTraining.load(out / "probe-checkpoint.pt", device="cpu")
    for _ in range(4):
        reloaded.step()
    exact = all(torch.equal(v, reloaded.agent.policy.state_dict()[k]) for k, v in expected.items())
    exact = exact and np.array_equal(expected_obs, reloaded.obs)
    if not exact:
        raise RuntimeError("CAPQL CPU continuation does not reproduce the uninterrupted run")
    timings = {}
    for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        candidate = CAPQLTraining(args.environment, args.seed, device=device)
        candidate.agent.policy.load_state_dict(reloaded.agent.policy.state_dict())
        for dst, src in zip(candidate.agent.q_nets, reloaded.agent.q_nets):
            dst.load_state_dict(src.state_dict())
        for dst, src in zip(candidate.agent.target_q_nets, reloaded.agent.target_q_nets):
            dst.load_state_dict(src.state_dict())
        candidate.agent.replay_buffer.buffer = reloaded.agent.replay_buffer.buffer
        random.seed(12345)
        torch.manual_seed(12345)
        for _ in range(5):
            candidate.agent.update()
        if device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(64):
            candidate.agent.update()
        if device == "cuda":
            torch.cuda.synchronize()
        timings[device] = (time.perf_counter() - started) / 64
        candidate.close()
    report = {"task": args.environment, "probe_environment_interactions": 1028,
              "resume_continuation_exact": exact, "seconds_per_real_update": timings,
              "preferred_device": min(timings, key=timings.get)}
    write_json(out / "probe-result.json", report)
    print(json.dumps(report), flush=True)
    trainer.close()
    reloaded.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment", choices=list(TRAINING_BUDGETS), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", required=True)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--probe", action="store_true")
    arguments = parser.parse_args()
    if arguments.budget is not None and arguments.budget <= 0:
        parser.error('--budget must be a positive number of environment transitions')
    probe(arguments) if arguments.probe else run(arguments)


if __name__ == "__main__":
    main()
