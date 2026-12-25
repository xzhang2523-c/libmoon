"""Replay a trained policy from its weights and frozen observation statistics."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from libmoon.problem.morl.pgmorl import make_pgmorl
from .train import Moments, evaluate, load_policy, make_model


def replay(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    env = make_pgmorl(record["environment"])
    try:
        vector = record.get("method") in {"mtche", "pmgda"}
        model = make_model(env, 2 if vector else 1)
        stats = Moments(env.observation_space.shape[0])
        load_policy(path.with_suffix(".npz"), model, stats)
        return evaluate(env, model, stats, record["seed"])
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    files = sorted(args.runs.glob("*.json"))
    if not files:
        parser.error("No training records found")
    for path in files:
        observed = replay(path)
        expected = json.loads(path.read_text(encoding="utf-8"))["evaluations"][-1]
        if observed["length"] != expected["length"]:
            raise ValueError(f"Episode length changed for {path}")
        np.testing.assert_allclose(observed["returns"], expected["returns"],
                                   atol=1e-6, rtol=1e-8, err_msg=path.name)
    print(f"Verified {len(files)} final episodes")


if __name__ == "__main__":
    main()
