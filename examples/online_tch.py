"""Compare OMD-TCH and AdaOMD-TCH on the two-objective LibMOON VLMOP1."""

import argparse

import torch

from libmoon.problem.synthetic import VLMOP1
from libmoon.solver.online import AdaOMDTCH, OMDTCH


def run(method, dual, steps=120):
    problem = VLMOP1(n_var=2)
    x = torch.tensor([-0.8, 0.8], dtype=torch.float64, requires_grad=True)
    preference = x.new_tensor([0.8, 0.2])
    solver = method(x, preference, lr=0.5, dual_lr=1.0, dual=dual,
                    bounds=(problem.lbound, problem.ubound))
    for _ in range(steps):
        solver.step(problem.evaluate(x)[0])

    # The state x is the next online decision. Evaluate the converted output.
    solution = solver.solution()
    values = problem.evaluate(solution)[0]
    print(f"{method.__name__:10s} {dual:3s}  x={solution.tolist()}  "
          f"losses={values.tolist()}  TCH={(preference * values).max().item():.6f}")
    return solution, values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dual", choices=("eg", "pgd"), default="eg")
    parser.add_argument("--method", choices=("omd", "adaomd", "both"), default="both")
    args = parser.parse_args()
    for key, method in (("omd", OMDTCH), ("adaomd", AdaOMDTCH)):
        if args.method in (key, "both"):
            run(method, args.dual)
