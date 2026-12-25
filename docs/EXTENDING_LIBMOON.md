# Add a problem and a gradient method

The executable tutorial is `examples/custom_problem_and_method.py`. It defines a
new problem and a known weighted-sum gradient rule outside the library, then uses
the installed `GradientCallbackSolver`. Neither a problem registry edit nor a
solver-name modification is needed in the user project.

## Define a problem

Subclass `libmoon.problem.synthetic.mop.BaseMOP`, specify `n_var`, `n_obj`,
`problem_name`, and optional `lbound`/`ubound` arrays. Implement
`_evaluate_torch(x)` and `_evaluate_numpy(x)` returning `(K, n_obj)` arrays for
decisions of shape `(K, n_var)`. The Torch path must retain the gradient graph,
device and floating precision; do not convert it to NumPy internally. The NumPy
path supports independent result verification.

The tutorial's problem is

```text
f1(u,v) = 1 + (u-1)^2 + v^2
f2(u,v) = 1 + (u+1)^2 + v^2
(u,v) in [-2,2]^2
```

Its gradients are `[2(u-1), 2v]` and `[2(u+1), 2v]`. For nonnegative weights
`w1+w2=1`, the weighted optimum is `(u*,v*)=(w1-w2,0)`. Completing the square
gives the exact weighted objective gap `(u-u*)^2+v^2`. These identities let the
tutorial check gradients and final quality without a learned reference front.
They are properties of this example, not a general Pareto oracle.

## Define a gradient callback

```python
def weighted_gradient(*, jacobian, decisions, losses, preferences, iteration):
    return torch.einsum("km,kmn->kn", preferences, jacobian)

solver = GradientCallbackSolver(
    problem, weights, weighted_gradient,
    preference_meaning="scalarization_weights",
    hv_ref=[15.0, 15.0], step_size=0.05, n_epoch=80, tol=None,
)
result = solver.solve(initial_decisions)
```

Import `GradientCallbackSolver` from `libmoon.solver.gradient.methods` and Torch
with `import torch`. `initial_decisions` is a finite float32/float64 Tensor;
its device and precision determine callback tensors and optimizer execution.
Preferences are finite real `(K,m)` inputs converted to that device/precision.
Their numerical constraints and meaning belong to the chosen method: the tutorial
uses positive unit-sum scalarization weights, not assigned objective-space rays.
The solver requires a nonempty `preference_meaning` declaration and an explicit
finite HV reference of shape `(m,)`.

| Callback keyword | Shape / meaning |
| --- | --- |
| `jacobian` | `(K,m,n)`, each particle's objective gradients |
| `decisions` | `(K,n)`, current decisions |
| `losses` | `(K,m)`, raw current objectives |
| `preferences` | `(K,m)`, user inputs with declared meaning |
| `iteration` | Zero-based update index |

Return a Torch **gradient** of shape `(K,n)`, with the same device and dtype as
`decisions`. Do not return a negated descent step: Adam applies the update sign.
Return tensors must be finite; shape/device/dtype mismatches fail explicitly.
Callback exceptions propagate; no fallback method is substituted.

Tensor inputs are detached copies, so callback edits cannot mutate the optimizer
state or its objective graph. Output is detached and copied as the optimizer
gradient. This entry point does not provide differentiation through the solver
or access to higher-order derivatives.

The callback may combine particles' gradients to construct its result, but the
**problem objectives must have independent rows**: `f_i` depends only on `x_i`.
The Jacobian helper supplies diagonal particle blocks. Objectives coupled across
rows require a different derivative contract and are unsupported here; this
independence is a caller obligation, not automatically detected. The tutorial
assumes deterministic objective evaluations.

## What the solver owns

The entry point reuses the existing Adam loop, finite-box projection, tolerance
check and result format. It supports unconstrained problems or finite boxes,
and rejects declared general constraints (`n_cons != 0`). Bounds must have shape
`(n_var,)` and width greater than `2e-5`; the existing projection uses a `1e-5`
interior margin. Initial decisions must lie inside the supplied box.

`tol=None` or zero uses the entire update budget. Positive `tol` stops when the
maximum absolute projected coordinate change is small enough. This is step
stagnation, not a Pareto optimality certificate. A raw gradient property does not
automatically survive Adam or projection. Callbacks needing another optimizer,
line search, stochastic minibatch lifecycle, full coupled-row Jacobian or general
constraints require a separate solver design.

Results include matching final `x/y`, pre-update `y_history/hv_history`,
`step_norm_history`, `n_iter`, `stop_reason`, `hv_ref`, `preference_meaning` and
`update_rule`. The explicit reference controls both historical and final HV
reporting in the tutorial. Existing solvers retain their named default references.

The weighted callback is intentionally simple. Existing `GradAggSolver(...,
agg_name='LS')` avoids computing the full Jacobian for this special case and is
the appropriate ordinary weighted-sum entry point. This tutorial demonstrates
extension mechanics, not a new algorithm or an efficiency improvement.

## Execute, save and verify

Use an activated environment with LibMOON installed, as in [the first-run
tutorial](FIRST_RUN.md). Run these commands from the checkout, or copy the
example into your own directory and adjust its path. The CPU command also works
with a CUDA-enabled Torch installation.

```powershell
python examples/custom_problem_and_method.py --device cpu --output build/results/custom.npz
python examples/custom_problem_and_method.py --verify build/results/custom.npz
```

Select `--device cuda` to use an available GPU with CUDA-enabled Torch. The output
file is overwritten if it already exists; use a new path to retain earlier runs.
Verification reads saved arrays on
CPU without running optimization, checks final objectives/feasibility/HV, and
recomputes the analytic weighted optimum and gap. The NPZ includes weights,
initial/final decisions, objective values, optimizer settings and result fields.
It is a final-state tutorial check, not the full source/trajectory audit provided
by the separate benchmark workflow.

The distribution validator copies the tutorial outside the checkout and executes
it against the installed wheel, including GPU execution when `--require-cuda` is
set. Tests compare its Jacobian and first Adam step with analytic formulas on
CPU/CUDA and float32/float64, compare the callback with existing linear
scalarization, verify mutation isolation and exercise invalid returns and errors.

See [the support matrix](SUPPORTED_USER_WORKFLOWS.md) for evidence boundaries and
[the user workflows](SUPPORTED_USER_WORKFLOWS.md) for ordinary built-in method examples.
