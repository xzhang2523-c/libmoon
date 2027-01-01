"""Validate wheel contents and test imports away from the source checkout."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    wheel = args.wheel.resolve()
    with ZipFile(wheel) as archive:
        names = set(archive.namelist())
    required = {
        "libmoon/solver/_simplex.py",
        "libmoon/solver/bilevel/__init__.py",
        "libmoon/solver/bilevel/solvers.py",
        "libmoon/solver/bilevel/_core.py",
        "libmoon/solver/gradient/methods/epo_solver.py",
        "libmoon/solver/gradient/methods/pmgda_solver.py",
        "libmoon/solver/gradient/methods/core/lp_validation.py",
        "libmoon/model/tabular_predictor.py",
        "libmoon/third_party/MultiObjectiveOptimization-LICENSE.txt",
        "libmoon/third_party/EPOSearch-LICENSE.txt",
        "libmoon/third_party/pyDOE2-LICENSE.txt",
        "libmoon/third_party/sources.json",
        "libmoon/third_party/README.md",
        "libmoon/third_party/DATASETS.md",
        "libmoon/solver/psl/core_psl.py",
        "libmoon/solver/psl/hv1_workflow.py",
        "libmoon/solver/mobo/qlogehvi_workflow.py",
        "libmoon/solver/mobo/qlognparego_workflow.py",
        "libmoon/solver/morl/gpils_workflow.py",
        "libmoon/model/cifar100_conditional_hv2.py",
        "libmoon/solver/psl/hv2_workflow.py",
        "libmoon/solver/value_only_ea.py",
        "libmoon/solver/morl/capql_cli.py",
        "libmoon/solver/morl/morld_workflow.py",
        "libmoon/solver/morl/pgmorl_baselines_workflow.py",
        "libmoon/solver/mobo/utils/lhs.py",
        "libmoon/config/problem.json",
        "libmoon/config/pmgda.json",
    }
    missing = required - names
    if missing:
        raise SystemExit(f"Missing package files: {sorted(missing)}")
    outside_scope = {
        "libmoon/solver/bilevel.py", "libmoon/solver/fosmo.py",
        "libmoon/solver/fosmo_storm.py", "libmoon/solver/forum.py",
        "libmoon/model/forum_training.py",
        "libmoon/problem/synthetic/bilevel_quadratic.py",
        "libmoon/problem/synthetic/fosmo_linear.py",
        "libmoon/problem/synthetic/fosmo_stochastic.py",
    }
    unexpected = names & outside_scope
    if unexpected:
        raise SystemExit(f"Wheel contains out-of-scope modules: {sorted(unexpected)}")
    if any(name.startswith(("build/", "tests/")) or "/data/MNIST/" in name or
           (name.startswith("libmoon/problem/mtl/mtl_data/") and name.endswith(".csv"))
           for name in names):
        raise SystemExit("Wheel contains development or downloaded dataset files")
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", str(wheel)], check=True)
    with tempfile.TemporaryDirectory(prefix="libmoon-wheel-") as directory:
        subprocess.run([sys.executable, "-I", "-c", """
import json
import importlib.util
from importlib.metadata import version
from pathlib import Path
import torch
import libmoon
from libmoon.solver.bilevel import MOMLSolver, MORBiTSolver, FORUMSolver, WCMHGDSolver, WCPenaltySolver
from libmoon.solver.gradient.methods import EPOSolver, MGDASolver
from libmoon.solver.psl.core_psl import BasePSLSolver
from libmoon.solver.mobo.utils.lhs import lhs
from libmoon.util import get_problem, get_prefs
assert libmoon.__version__ == version("libmoon")
root = Path(libmoon.__file__).parent
for name in ('libmoon.solver.fosmo', 'libmoon.solver.fosmo_storm', 'libmoon.solver.forum',
             'libmoon.model.forum_training', 'libmoon.problem.synthetic.bilevel_quadratic',
             'libmoon.problem.synthetic.fosmo_linear', 'libmoon.problem.synthetic.fosmo_stochastic'):
    assert importlib.util.find_spec(name) is None, name
assert json.loads((root / 'config/problem.json').read_text(encoding='utf-8'))
problem = get_problem('ZDT1', n_var=5)
solver = EPOSolver if all(importlib.util.find_spec(m) for m in ("cvxpy", "cvxopt")) else MGDASolver
result = solver(problem, get_prefs(3, clip_eps=0.1), n_epoch=2).solve(torch.full((3, 5), 0.5))
assert result['y'].shape == (3, 2)
print('Installed wheel imports and optimization: PASS', solver.__name__)
"""], cwd=directory, check=True)


if __name__ == "__main__":
    main()
