"""Reproduce VLMOP2 PSL Table 7 and Figure 4 from scratch on CPU."""

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

from . import DEFAULT_OUTPUT, EPS, LR, METHODS, SEEDS, B, D, N, T


def train(name, seed, folder, *, steps=T):
    """Fit one network. The published protocol always uses T updates."""
    import numpy as np
    import torch

    import libmoon.solver.psl.core_psl as core
    from libmoon.metrics.metrics import compute_indicators
    from libmoon.problem.synthetic.vlmop import VLMOP2
    from libmoon.util.prefs import get_prefs

    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    task = VLMOP2(n_var=D)
    method = METHODS[name]
    net = core.BasePSLSolver(
        task, batch_size=B, device="cpu", lr=LR, epoch=steps, solver_name=method
    )
    initial = hashlib.sha256(
        b"".join(k.detach().numpy().tobytes() for k in net.model.parameters())
    ).hexdigest()
    prefs = get_prefs(N, 2, clip_eps=EPS)
    t0 = time.perf_counter()
    if net.is_agg:
        model, trace = net.solve()
        stats = net.diagnostics
    else:
        from .directions import solve

        model, trace, stats = solve(net)
    model.eval()
    with torch.no_grad():
        x = model(prefs)
        y = task.evaluate(x)
    if len(trace) != steps or not np.isfinite(trace).all() or not torch.isfinite(y).all():
        raise FloatingPointError("Invalid training history or prediction")
    p, x, y = [z.numpy() for z in (prefs, x, y)]
    metrics = compute_indicators(y.astype(float), p.astype(float), ref_point=[1.0, 1.0])
    elapsed = round(time.perf_counter() - t0, 3)
    info = dict(
        method=name,
        solver=method,
        seed=seed,
        n_var=D,
        batch=B,
        epochs=steps,
        lr=LR,
        n_eval=N,
        clip_eps=EPS,
        start_sha256=initial,
        metrics=metrics,
        seconds=elapsed,
        details=stats,
        torch=torch.__version__,
        python=platform.python_version(),
        numpy=np.__version__,
    )
    folder.mkdir(exist_ok=True, parents=True)
    prefix = folder / (name + "-" + str(seed))
    torch.save(model.state_dict(), prefix.with_suffix(".pt"))
    np.savez_compressed(prefix.with_suffix(".npz"), prefs=p, x=x, y=y, loss=np.array(trace))
    prefix.with_suffix(".json").write_text(
        json.dumps(info, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(name, seed, elapsed, "s", np.round(list(metrics.values()), 5).tolist(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if (
        args.workers < 1
        or len(set(args.methods)) != len(args.methods)
        or len(set(args.seeds)) != len(args.seeds)
    ):
        parser.error("Use a positive worker count and unique methods and seeds.")
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ.update(MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES="-1", TQDM_DISABLE="1")
    if args.workers == 1 or len(args.methods) == 1:
        import torch

        torch.set_num_threads(1)
        for name in args.methods:
            for seed in args.seeds:
                train(name, seed, args.output / "runs")
    else:
        from concurrent.futures import ThreadPoolExecutor

        def worker(name):
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "scripts.vlmop2_psl.train",
                    "--workers",
                    "1",
                    "--output",
                    str(args.output),
                    "--methods",
                    name,
                    "--seeds",
                    *map(str, args.seeds),
                ],
                check=True,
            )

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(worker, args.methods))


if __name__ == "__main__":
    main()
