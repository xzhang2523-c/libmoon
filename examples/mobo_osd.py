"""Run the VLMOP2 panel of Ngo et al. (NeurIPS 2025), Figure 3."""
import argparse
from pathlib import Path

import numpy as np
import torch

from libmoon.problem.synthetic.vlmop import VLMOP2
from libmoon.solver.mobo.unified_workflow import run_mobo


def run(output, seed, budget=200, batch=4):
    # The authors use [-2, 2]^5 and draw_sobol_samples(q=1) after seeding Torch.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        design = torch.quasirandom.SobolEngine(5, scramble=True).draw(20, dtype=torch.double)
    problem = VLMOP2(n_var=5, lbound=np.full(5, -2.), ubound=np.full(5, 2.))
    return run_mobo(problem.evaluate, method="mobo_osd", identity="vlmop2_d5_m2_physical_pm2.v1",
                    bounds=[problem.lbound, problem.ubound], n_obj=2, reference=[1., 1.],
                    output=output, initial_design=design.numpy(), seed=seed,
                    budget=budget, batch=batch, solver_options={"n_beta": 20})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--budget", type=int, default=200)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    result = run(args.output, args.seed, args.budget, args.batch)
    print("Evaluations", result["charged"], "HV", result["primary_hv"])
