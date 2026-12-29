"""Run one of the LibMOON or pymoo evolutionary algorithms on a LibMOON problem."""

import argparse

from libmoon.solver.moea import MOEA_BACKENDS, MOEA_METHODS, solve_moea
from libmoon.solver.moea.backend import canonical_method
from libmoon.util import get_problem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=MOEA_BACKENDS, default="pymoo")
    parser.add_argument("--method", type=canonical_method, choices=MOEA_METHODS, default="nsga3")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget", type=int, default=300)
    args = parser.parse_args()
    problem = get_problem("DTLZ2", n_obj=3)
    options = {}
    if args.method in ("rnsga2", "rnsga3"):
        options["ref_points"] = [[0.2, 0.4, 0.9], [0.9, 0.4, 0.2]]
    if args.method == "ctaea":
        # Illustrative extra inequality, separate from standard DTLZ2.
        options["constraints"] = lambda x: x[:, 0] + x[:, 1] - 1.0

    result = solve_moea(problem, args.method, backend=args.backend, seed=args.seed, population_size=15,
                        budget=args.budget, reference=[1.2] * 3, **options)
    print(f"{result['backend']}  {result['method']}  evaluations={result['point_evaluations']}  "
          f"nondominated={len(result['y'])}  HV={result['hypervolume']:.6f}")


if __name__ == "__main__":
    main()
