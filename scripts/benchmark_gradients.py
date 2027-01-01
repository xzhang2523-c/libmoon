"""Reproducible kernel measurements. Use an installed LibMOON wheel."""
import argparse
import json
from pathlib import Path
import statistics
import time

import torch
import libmoon as lm
from libmoon.util.gradient import get_moo_Jacobian_batch


def measure(fn, device, warmup, repeats):
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        fn()
    sync()
    peak = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        sync()
        samples.append((time.perf_counter_ns() - start) * 1e-6)
    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device) - base
    return dict(median_ms=statistics.median(samples), peak_cuda_bytes=peak)


def run(device="cpu", sizes=(8, 32, 128), warmup=4, repeats=15):
    device = torch.device(device)
    if warmup < 0 or repeats < 1 or not sizes or min(sizes) < 1:
        raise ValueError("Expected positive sizes and repeats, and nonnegative warmup")
    problem = lm.problem("VLMOP2", n_var=10)
    rows = []
    generator = torch.Generator().manual_seed(42)
    for k in sizes:
        x = torch.rand((k, 10), dtype=torch.float64, generator=generator).to(device)
        x = (2 * x - 1).requires_grad_()
        y = problem.evaluate(x)
        reference = get_moo_Jacobian_batch(x, y, 2)
        for backend in ("exact_diagonal", "batched", "torch_func"):
            def kernel():
                return get_moo_Jacobian_batch(x, y, 2, problem=problem, jacobian_backend=backend)
            actual = kernel()
            torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-14)
            timing = measure(kernel, device, warmup, repeats)
            rows.append(dict(particles=k, backend=backend, **timing,
                             rows_per_second=1000*k/timing["median_ms"],
                             max_abs_error=float((actual - reference).abs().max())))
    return dict(schema="libmoon.jacobian.v1", version=lm.__version__, torch=str(torch.__version__),
                problem="VLMOP2", variables=10, dtype="float64", seed=42,
                threads=torch.get_num_threads(), warmup=warmup, repeats=repeats,
                device=str(device), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = run(args.device)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
