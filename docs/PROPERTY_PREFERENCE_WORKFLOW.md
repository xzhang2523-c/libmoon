# Property cases and preference workflow

`python -m libmoon.problem.synthetic.property_workflow` runs finite CPU
demonstrations with saved decisions, objectives, initialization and input
preferences. A separate `--verify` invocation recomputes objectives, box
feasibility and diagnostics. The existing example path remains an alias.

```bash
python -m libmoon.problem.synthetic.property_workflow --case convex2 --method ls --epochs 100 --output convex-ls.npz
python -m libmoon.problem.synthetic.property_workflow --case convex2 --method epo --grid pareto --epochs 100 --output convex-epo.npz
python -m libmoon.problem.synthetic.property_workflow --case convex2 --method pmgda --grid pareto --epochs 100 --output convex-pmgda.npz
python -m libmoon.problem.synthetic.property_workflow --verify convex-ls.npz
python -m libmoon.problem.synthetic.property_workflow --case convex3 --method mgda --epochs 1000 --output convex-mgda.npz
python -m libmoon.problem.synthetic.property_workflow --case convex3 --method pmgda --grid pareto --epochs 1000 --output convex-seven-rays.npz
```

Install the library first; the module entry works from outside the checkout.
Output files are created exclusively; use a new
path for each run. These examples use CPU float64, one Torch thread, step size
.03, a fixed update count and paired initialization across methods. LS, MGDA
and EPO use Adam; PMGDA defaults to direction-preserving backtracking.
They do not use a wall-clock deadline. No dataset or GPU is required.

| Case | Objectives and supported property | Reference diagnostic |
|---|---|---|
| `vlmop2` | Existing named VLMOP2, two variables and objectives | Finite objectives and feasible decisions; no analytic reference claimed here |
| `convex2` | Two positive common-Hessian strongly convex quadratics | Weighted minimizer `sum_i lambda_i a_i`; decision residual and scalarization gradient norm |
| `convex3` | Three positive common-Hessian strongly convex quadratics | Same identity, with three-dimensional decisions |
| `pl_candidate` | Rank-deficient least squares with two objectives and four variables | Each simplex scalarization satisfies PL with mu=2; residual `A x - sum_i lambda_i b_i` |
| `quasiconvex` | `1+log(1+q_i)`, with convex quadratic `q_i` | Convex sublevel sets; a negative Hessian eigenvalue witnesses nonconvexity |

The quadratics use `.5*(x-a_i)^T Q*(x-a_i)+1`. The least-squares objectives
are `.5*||A*x-b_i||^2+1`, with `A=[[1,0,1,0],[0,2,0,0]]`. Its nullspace
allows multiple minimizers; distance to the minimum-norm solution is not an
optimality residual. The PL statement uses
`0.5*||grad F_lambda||^2 >= mu*(F_lambda-F_lambda_star)` for simplex weights.
The `pl_candidate` name retains the unresolved scope of the proposed PL group;
it does not claim a separate vector-valued PL theorem.

LS inputs are nonnegative simplex scalarization weights. EPO and PMGDA inputs
are target rays through the objective origin. The same numerical vectors have
different meanings in these interfaces. EPO internally uses reciprocal ray
components as importance weights. Ray angles, perpendicular distances and EPO
imbalance are reported in the original positive objective units. Solver branch
thresholds are recorded from the actual solver configuration; satisfying them
is not a Pareto convergence certificate. Near the PMGDA distance threshold, the
core, directional update and report use the same exact comparison of the
represented floating-point inputs; the threshold itself is unchanged. For EPO
and PMGDA, `--grid pareto`
constructs target rays from explicit analytic Pareto decisions, stores their
objective values and recomputes them during verification. This grid is limited
to these target-ray methods because an LS weight has a different meaning.

MGDA uses the existing simplex minimum-norm gradient solver. It has no input
preference: saved vectors label paired initial trajectories only. Its final
simplex coefficients and minimum-norm convex gradient are reported separately
from scalarization or ray diagnostics. The default grid retains the previous
three/two-objective and four/three-objective examples. `--grid expanded` supplies
five two-objective vectors or seven three-objective vectors: the latter are the
uniform vector, three permutations of (.8,.1,.1) and three of (.45,.45,.1).
Changing the grid creates new trajectories and does not reinterpret old results.
The fixed legacy and expanded vectors are examples; for some cases they do not
intersect the feasible Pareto front. Use the Pareto-witness grid when a reachable
target is required.

The logarithmic transformation preserves Pareto order but can change weighted
minimizers and target-ray geometry. Its weighted minimizer is not compared with
the quadratic same-weight reference. A completed update budget establishes a
finite run, with final residuals reported as measured. These demonstrations
are not a frozen comparative benchmark or a method ranking.

EPO's imbalance and PMGDA's distance are different diagnostics and must be
interpreted in their respective units. For comparisons, document the actual
target geometry, initialization, budget, final quality and total method cost.
