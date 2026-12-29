# Many-objective problems

[Compare MosT and STCH-Set on 100 Multi-MNIST clients](problems/many-objective-radar.md) · [Radar coverage](problems/federated.md#radar-coverage)

Use `ManyObjective` for DTLZ1–7, MaF1–15, WFG1–9 and [STCH-Set](#stch-set) with three or more objectives.
Each row of the input is a decision vector. The output has one column per
objective. NumPy arrays and differentiable PyTorch tensors are supported.

```python
import torch
from libmoon.problem import ManyObjective
from libmoon.util import get_problem

problem = ManyObjective("DTLZ2", n_obj=10)  # 19 decision variables
x = torch.rand(8, problem.n_var, requires_grad=True)
y = problem.evaluate(x)
assert y.shape == (8, 10)
y.mean().backward()
front = problem.get_pf(n_points=256, seed=0)
assert front.shape == (256, 10)

other = get_problem("MaF1", n_obj=15)
```

The default is DTLZ2 with five objectives. For $m$ objectives, DTLZ1 uses
$m+4$ variables, DTLZ2–6 use $m+9$, and DTLZ7 uses $m+19$.
See the [catalog](PROBLEM_CATALOG.md) for WFG and MaF dimensions.

For DTLZ, MaF and WFG, request at least $m$ rows from `get_pf`. Each family uses its own geometry.
For example, DTLZ1 uses a simplex scaled by 0.5, DTLZ2–4 use the positive
orthant of the unit sphere, DTLZ5–6 collapse to a curve and DTLZ7 has
disconnected regions. The generator uses its own random seed.

## Run the three- or five-objective tutorial

The command-line example below has a narrower scope than the problem class.

After the [first-run installation](FIRST_RUN.md), run the following commands
from the checkout with your chosen environment activated:

```powershell
python examples/many_objective_workflow.py --objectives 3 --device cuda --output reports/dtlz2-three.npz
python examples/many_objective_workflow.py --objectives 5 --device cuda --output reports/dtlz2-five.npz
python examples/many_objective_workflow.py --verify reports/dtlz2-five.npz
```

Use `--device cpu` where needed. CUDA must be available when explicitly
requested; the example does not silently change devices. Verification is CPU
based and can run in a different process or environment. The output path must
end in `.npz` and must not already exist.

The example solves DTLZ2 with eight candidate solutions, `n_var = n_obj + 4`,
100 Adam updates and float64. `--epochs` changes the budget. `--method LS`
selects linear scalarization; the default is Tche. The fixed seed generates
positive scalarization weights. They are not prescribed objective-space rays,
and the eight points are not eight independent experiment seeds.

The archive contains final decisions/objectives, initial decisions, weights,
the explicit reference point, update count and runtime metadata. Verification
checks shapes, bounds and preference meaning, recomputes DTLZ2 objectives using
pymoo, and independently calculates the union of eight dominated boxes by
inclusion-exclusion. The latter grows exponentially: this tutorial verifier
is deliberately restricted to eight points and is not a scalable HV algorithm.

Reference coordinates are all 3. HV changes with dimension and reference point;
do not compare three-objective and five-objective HV numbers as a quality ranking.
This short tutorial does not establish convergence, uniform front coverage,
relative solver performance or correctness of the full saved training trajectory.

The separate [support matrix](SUPPORTED_USER_WORKFLOWS.md) describes other solvers and the
pending higher-objective MGDA correction. The tutorial's LS/Tche paths do not
use that MGDA QP branch.

## Executed example checks

On 2026-09-26, five-objective Tche ran for 100 updates against the installed
main library in the fresh Torch 2.6 CPU environment. Three-objective Tche ran
for 100 updates using the separate candidate wheel and Torch 2.6 CUDA; that
wheel differs only in the unused MGDA file. Both archives were subsequently
verified in separate CPU processes. Three-objective LS was also exercised.
The working directory was outside the checkout and Python used `-I`.

Arrays and replay reports are in `validation/higher-objective-hv/tutorial-*`.
These example executions occurred after the 884-test full regression and are
not added to its count. They do not validate a fresh CUDA dependency install.

The four CPU combinations (3/5 objectives × LS/Tche) have also completed
separate solve/replay processes against the installed package. They are now
configured in the Linux/current CI job; remote execution remains pending.
See the CI workflow evidence（历史材料未随本快照提供）.

## STCH-Set

[Lin et al., ICLR 2025](https://arxiv.org/abs/2405.19650) · [Reference code](https://github.com/Xi-L/STCH-Set/blob/945dafadde98c38c0fd6f6ab977bc212ae799f19/problem.py) · [Runnable example](../examples/stch_set.py)

These three unbounded problems assign one loss to each observation. A seed
fixes the instance across evaluations. The same names work with `ManyObjective`
and `get_problem`.

| Problem | Factory name | Default objectives | Decision width |
| --- | --- | ---: | ---: |
| Convex quadratic | `quadratic_func` | 128 (also tested with 1,024) | `n_dim` |
| Mixed linear regression | `mixed_linear_regression` | 1,000 | `n_dim` |
| Mixed nonlinear regression | `mixed_nonlinear_regression` | 1,000 | `n_hidden * (n_dim + 2) + 1` |

```python
import torch
from libmoon.util import get_problem
from libmoon.solver.gradient import stch_set_loss

problem = get_problem("mixed_linear_regression", n_obj=1000, seed=7)
x = torch.randn(5, problem.n_var, requires_grad=True)
losses = problem.evaluate(x)
assert losses.shape == (5, 1000)
stch_set_loss(losses, mu=0.1).backward()
```

The default `protocol="code"` follows the authors' CPU float32 draw order,
cyclic teacher assignments and squared residuals. Defaults are `n_dim=10`,
`n_center=5`, `sigma=0.1` and `n_hidden=10` where applicable. For the
nonlinear run script use `n_hidden=5, sigma=1.0`. Nonlinear designs can
also be passed as batched `(W, p, q, o)` tensors via `pack` and `unpack`.

`protocol="paper"` uses Appendix B's random teacher assignments and
regularized regression loss, one half of the squared residual plus
`0.005 * ||x||²`. The linear features and teachers then follow Gaussian
distributions. The quadratic problem is unchanged. These problems have
no supplied Pareto front or box bounds. Use raw losses and avoid `get_pf`,
`normalize=True` and workflows that require finite bounds.
