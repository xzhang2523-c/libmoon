"""Download pinned inputs on request and compare three-block UC policies on CPU."""

import argparse
import json
from pathlib import Path

import scipy

from libmoon.problem.scuc import UC_PROBLEMS, fetch_uc_data
from libmoon.util import get_problem


def evaluate(problem, x, *, allow_incumbent=False):
    schedule = problem.solve(x, allow_incumbent=allow_incumbent)
    row = {
        "problem": problem.problem_name, "x": x, "target_gap": problem.gap,
        "seconds_limit": problem.seconds, "solver": "scipy.optimize.milp", "scipy": scipy.__version__,
        "controls": schedule["controls"][::problem.hours // 3].tolist(),
        "max_residual": max(schedule["residuals"].values()),
    }
    for key in ("cost_usd", "starts", "peak_flow_mw", "outages_checked", "mip_gap",
                "cuts", "inner_objective", "status", "feasible"):
        if key in schedule:
            row[key] = schedule[key]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true", help="Download missing selected inputs")
    parser.add_argument("--problem", choices=[*UC_PROBLEMS, "both"], default="SCUC-UCJL30")
    parser.add_argument("--seconds", type=float, default=240)
    parser.add_argument("--gap", type=float, default=0.01)
    parser.add_argument("--allow-incumbent", action="store_true",
                        help="Also report verified time-limited schedules with their actual gaps")
    parser.add_argument("--output", type=Path, help="New JSON file for the evaluation records")
    args = parser.parse_args()
    names = list(UC_PROBLEMS) if args.problem == "both" else [args.problem]
    if args.output and args.output.exists():
        parser.error("Choose a new output file")
    if args.fetch:
        fetch_uc_data(args.data_dir, names)
    records = []
    for name in names:
        problem = get_problem(name, data_dir=args.data_dir, gap=args.gap, seconds=args.seconds)
        levels = (0.0, 0.5, 1.0) if problem.network else (0.0, 1.0)
        for level in levels:
            record = evaluate(problem, [level] * 3, allow_incumbent=args.allow_incumbent)
            print(json.dumps(record, allow_nan=False), flush=True)
            records.append(record)
    if args.output:
        with args.output.open("x", encoding="utf8") as stream:
            json.dump(records, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
