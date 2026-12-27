"""Compare the two PSL-DirHV-EI gradients at the first training step on RE21 and ZDT1."""

import csv
import sys

import numpy as np
import torch
from botorch.utils.sampling import sample_simplex
from botorch.utils.transforms import normalize

from libmoon.solver.mobo.methods.base_psl_model import ParetoSetModel
from libmoon.solver.mobo.methods.numerics import directional_ei_gradient, normalize_objectives
from libmoon.solver.mobo.methods.psldirhvei_solver import PSLDirHVEISolver
from libmoon.solver.mobo.surrogate_models import GaussianProcess
from libmoon.solver.mobo.utils.lhs import lhs
from scripts.mobo_comparison.problems import comparison_problem

from .historical import upstream_gradient
from .protocol import BATCH, BUDGET, PAPER_REF, PROBLEMS, SEEDS, checkpoints


def first_step(problem_name, seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    problem = comparison_problem(problem_name, n_var=PROBLEMS[problem_name])
    design = lhs(problem.n_var, samples=checkpoints(problem_name)[0])
    solver = PSLDirHVEISolver(problem, design, BUDGET, BATCH, ref_point=PAPER_REF)
    low, high = solver.bounds
    x = low + (high - low) * solver.x_init
    solver._record(x, problem.evaluate(x))
    y = normalize_objectives(solver.y)
    solver.train_y_nds = y[solver.idx_nds[0]]
    solver.z = -0.1 * y.new_ones((1, 2))
    gps = GaussianProcess(problem.n_var, problem.n_obj)
    gps.fit(normalize(x, solver.bounds).numpy(), y.numpy())
    model = ParetoSetModel(problem.n_var, problem.n_obj).double()
    samples = sample_simplex(d=2, n=solver.n_pref_update - 2)
    pref = torch.cat([samples.double(), torch.eye(2, dtype=torch.float64)]).clamp_min(1e-6)
    incumbent, _ = solver._get_xis(pref)
    pred = gps.evaluate(model(pref).detach().numpy(), cal_std=True, cal_grad=True)
    mean, std, dm, ds = (torch.from_numpy(pred[k]) for k in ("F", "S", "dF", "dS"))
    args = mean, std, incumbent, dm, ds
    return [
        problem_name,
        seed,
        *(fn(*args).abs().max().item() for fn in (upstream_gradient, directional_ei_gradient)),
    ]


if __name__ == "__main__":
    torch.set_num_threads(1)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["problem", "seed", "upstream_max_abs", "plus_max_abs"])
    writer.writerows(first_step(name, seed) for name in ("RE21", "ZDT1") for seed in SEEDS)
