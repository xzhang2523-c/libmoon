"""Value-only ES-MGDA/LS: run, save, resume or verify a deterministic example."""
import argparse
import json
from pathlib import Path

import numpy as np

from libmoon.problem.synthetic.property_cases import CommonQuadratic
from libmoon.solver.zeroth_order import VectorValueOracle, ZerothOrderMOO


ORACLE_ID = "libmoon.common_quadratic2.global_formula.v1"


def value_function(x):
    # The existing quadratic formula is defined globally; no box-clipped probes.
    return CommonQuadratic(2).evaluate(x)


def verify_result(path):
    solver = ZerothOrderMOO.load(path, value_function, expected_oracle_id=ORACLE_ID)
    if solver.failed:
        raise ValueError("Saved oracle failure needs inspection")
    state = solver.state_dict()
    if (len(solver.history) != solver.updates + 1
            or solver.oracle.search_queries != 2 * solver.config["directions"] * solver.updates
            or solver.oracle.reporting_queries != solver.updates + 1
            or solver.oracle.queries > solver.oracle.query_budget):
        raise ValueError("Trajectory/query accounting mismatch")
    x = np.array([row["x"] for row in solver.history])
    saved = np.array([row["objectives"] for row in solver.history])
    np.testing.assert_allclose(saved, value_function(x), atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(x[-1], solver.x)
    for step, row in enumerate(solver.history):
        if row["update"] != step or row["queries"] != 1 + step * (
                2 * solver.config["directions"] + 1):
            raise ValueError("Saved query sequence mismatch")
    if solver.state_dict() != state:
        raise AssertionError("Verification must not mutate saved query/RNG state")
    return dict(**solver.summary(), objective_replay=True,
                diagnostic_vector_evaluations=len(x), diagnostic_gradients_used=0,
                diagnostic_cost_in_search_budget=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--verify", type=Path)
    ap.add_argument("--updates", type=int, default=40, help="Additional updates on resume")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--method", choices=["mgda", "ls"])
    ap.add_argument("--directions", type=int)
    ap.add_argument("--sigma", type=float)
    ap.add_argument("--step-size", type=float)
    ap.add_argument("--query-budget", type=int)
    args = ap.parse_args()
    if args.verify:
        if args.output or args.resume:
            ap.error("--verify is a separate read-only operation")
        report = verify_result(args.verify)
    else:
        if not args.output:
            ap.error("--output is required")
        settings = [args.seed, args.method, args.directions, args.sigma,
                    args.step_size, args.query_budget]
        if args.resume:
            if any(v is not None for v in settings):
                ap.error("Resume uses saved settings and query budget")
            solver = ZerothOrderMOO.load(args.resume, value_function,
                                        expected_oracle_id=ORACLE_ID)
        else:
            seed = 0 if args.seed is None else args.seed
            oracle = VectorValueOracle(value_function, 2, 2, ORACLE_ID,
                                       4000 if args.query_budget is None else args.query_budget)
            solver = ZerothOrderMOO(
                oracle, np.random.default_rng(seed).uniform(-0.8, 0.8, 2), seed=seed,
                method="mgda" if args.method is None else args.method,
                directions=16 if args.directions is None else args.directions,
                sigma=0.05 if args.sigma is None else args.sigma,
                step_size=0.08 if args.step_size is None else args.step_size)
        solver.run(args.updates)
        solver.save(args.output)
        report = solver.summary()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
