# Nash-MTL numerical policies and checkpoint identities

The adapted author source is `AvivNavon/nash-mtl` at
`cce18403ef5557a6b30f4ba43b896117107d6902`,
`methods/weight_methods.py`. Shared task gradients determine coefficients;
the weighted loss scales private gradients too, and only shared gradients
receive the norm-1 clipping operation.

`NashMTLCore` makes numerical policy part of the saved method configuration.
The trainers accept `nash_numerical_policy` explicitly. A checkpoint from one
policy cannot be loaded as another policy.

| Policy | Saved schema | Subproblem and failure behavior |
| --- | --- | --- |
| `author` | `libmoon.nashmtl.v1` | Original log/ECOS behavior, including observable previous-iterate exception handling |
| `soc_domain_safe` | `libmoon.nashmtl.v2` | Positive current-Gram domain repair, equivalent equilibrated SOC constraints, ECOS with original-unit primal/dual certificates |
| `log_cvxopt_domain_safe` | `libmoon.nashmtl.v7` | Same positive-domain repair and finite CCCP contract, original log constraints with exact derivatives, explicit CVXOPT nonlinear convex backend and original-unit KKT certificates |
| `log_cvxopt_equilibrated` | `libmoon.nashmtl.v8` | Equivalent diagonal coordinates and a separate strictly feasible inner-solver start; preserves the CCCP linearization point and original-unit certificates |

The v2 policy remains the compatibility default. Longer real CIFAR prefixes
exposed native `optimal_inaccurate` failures that short probes had missed.
Those statuses raise before a model update and are not accepted as successful
training. The v7 policy is an explicit backend variant for the affected paths:

```python
from libmoon.model.cifar100_training import CIFAR100Trainer

trainer = CIFAR100Trainer(
    "nashmtl", seed=0, device="cuda",
    nash_numerical_policy="log_cvxopt_domain_safe",
)
```

A later v7 CIFAR seed2 path returned native `unknown` at epoch91 after an
accepted epoch90 checkpoint. The saved late Gram was reproduced and repaired
with explicit `log_cvxopt_equilibrated` v8. It uses
`z = sqrt(diag(raw Gram)) * alpha`, retains the original linearization point,
and changes the inner solver's starting guess independently. Native optimal
status and the original `1e-7` feasibility/KKT gates remain required. There is
no ridge, cached-coefficient acceptance or relaxed threshold.

Select v8 explicitly with `nash_numerical_policy='log_cvxopt_equilibrated'`.
The completed historical seed2 is a v7-to-v8 bridge: first90 epochs v7,
last10 epochs v8. It is one path, not a pure-v7 success or a pure-v8 three-seed
study. The original failure and parent checkpoint remain separate evidence.

For normalized Gram `G`, Frobenius scale `s`, and positive previous point `a`,
the finite CCCP subproblem minimizes

`[G.sum(0) + (1/a + (1/(G@a))@G)/s] @ alpha`

subject to `-log(s*alpha_i)-log((G@alpha)_i) <= 0`. The v7 backend differentiates
these original convex constraints directly. It divides the complete linear
objective by one positive scalar and restores dual units before checking KKT.
Neither the feasible set nor the exact subproblem minimizers change. It does
not replace finite CCCP with a converged bargaining root or simplex weights.

The guarded policies retain the finite 20-iteration outer budget by default,
the source stop ordering, residual stop `1e-3` and coefficient-change stop
`1e-6`. The v7 inner budget is 100 iterations, with absolute/relative/feasibility
tolerances `1e-10`, and LDL factorization and three linear-system refinement passes. It requires
native `optimal` status, original primal products at least `1-1e-7`, and
original-unit stationarity, nonnegative dual and complementarity errors at
most `1e-7`. Solver exceptions or failed certificates raise before the model
update; there is no automatic alternate-backend retry. CVXOPT options are local
to the solve and do not alter the caller's process-global solver options.

The domain repair is a substantive difference from executing the author code
outside its log domain: a previous coefficient vector may have positive
entries while `G@a` has negative entries. In that case the original
linearization is undefined. A successful solver status alone does not make
that source result a valid comparison. Report such cases as guarded numerical
variants and preserve their original failures.

Regression fixtures contain eleven real CIFAR Gram/previous-state cases that
exposed earlier numerical failures. Independent original-log finite-CCCP
comparisons also cover the real eight-target RF1 state. These same-state checks
do not establish cross-GPU bitwise training equivalence or full-run convergence.
Frozen experiment packages keep their original code and method identity.
