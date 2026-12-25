# Method definitions, update configuration and EPO numerical construction

Updated 2026-10-13. These definitions describe the current synthetic/discrete
gradient interfaces and distinguish them from full original-paper experiments.
Package version 0.2.2 is a development version; identify an implementation by its
source revision and validation receipt, rather than the version string alone.

## Directions and outer updates

| Method | Direction or search rule | Preference meaning and implementation setting |
| --- | --- | --- |
| LS | Weighted sum of objective gradients | Supplied coefficients are scalarization weights |
| Tche | Subgradient of `max_i w_i*(f_i-z_i)` | The active objective's gradient includes its weight; ties follow the implemented max selection |
| MGDA | Exact simplex minimum-norm problem on the full decision Jacobian | Preferences are unused in this synthetic entry; exact 0/1 endpoint optima are allowed |
| EPO | Original balancing/dominance LP on the objective-gradient Gram matrix | Positive target ray `pref` maps to importance weights `r=1/pref`; default `eps=1e-4`, `relax=False` |
| PMGDA | Tangent prediction subproblem for `h<=h_tol`; normalized-gradient correction LP otherwise | Default `h_tol=0.01`, `sigma=0.95`; zero-gradient and threshold-boundary policies are explicit |
| NSGA-II | Third-party pymoo NSGA2 | Evolutionary selection does not use the gradient solvers' assigned rays |

The shared discrete gradient loop uses Torch Adam with the supplied learning rate
and default Adam parameters, followed by problem-bound projection. The optimizer
was already Adam in the LibMOON author baseline
`b43d8252ec0deba940786dc7fdbb05d1728b467c` (2025-03-28); the 2024 historical snapshot
`566f85abbe602feb3d67f0fc0c6256b760ff997d` used SGD. The EPO numerical repair does
not change this outer update. A certificate for a raw direction concerns that
direction; it does not establish common descent or tangency after Adam and projection.

For EPO, PMGDA and the synthetic MGDA entry, the update gradient is the
coefficient-weighted sum of the same per-point Jacobian rows supplied to the
core. A second backward pass over the entire batch could introduce cross-row
derivatives that were absent from that core problem; the solve loop now applies
the certified row combination directly. The methods' per-point interpretation
does not establish a joint optimization guarantee for coupled population objectives.

Public solve regressions run on CPU and, when available, CUDA, covering two,
three and five objectives and float32/float64. They check Adam moment accumulation
and reset, projection, step stopping, recording modes, and final-state correspondence.
Observers compare actual Jacobians, coefficient combinations, optimizer gradients,
first/second moments and unprojected proposals with analytic gradients, independent
HiGHS LPs/primal QPs and NumPy Adam equations. LP checks use feasibility and
optimality: a degenerate LP can return different valid optimal directions, so
equality to one reference solver's selected coefficients is not a correctness rule.
PMGDA NumPy rays retain
the objective dtype through constraint evaluation. EPO validates its positive
objective domain at the final state as well as before a direction solve. These
integration fixes preserve the core EPO LP and PMGDA subproblem formulas and the
default Adam configuration. See the executable
[public solve regressions](../tests/test_public_solve_acceptance.py) and the
[input/output contract](API_REFERENCE.md#preference-directed-epo-and-pmgda).

The bounded CUDA regressions were executed with PyTorch 2.6.0, CUDA 12.4 and an
RTX 4060 Laptop GPU. Objective differentiation, direction combination and Adam
operate on the decision tensor's device; the EPO LP and PMGDA LP/QP backends use
host-side GLPK/CVXOPT, and their coefficients return to the caller's dtype/device.
The seven saved EPO accuracy/degeneracy cases are checked through `EPOCore` on
both devices. Fixed-state acceptance concerns the tested current implementation;
benchmark results from earlier frozen revisions retain their execution identity.

The 2018 [MGDA/MGDA-UB author reference](https://github.com/isl-org/MultiObjectiveOptimization/tree/bf5bbb30371489a47f6440691d8934b70f7dfc3b)
uses 0.999/0.001 clipping at segment endpoints. The current exact endpoint policy
matches the exact QP and differs from that practical approximation. Common positive
Jacobian scaling preserves the mathematical QP; float64 and solver acceptance
remain numerical policies. The legacy `MGDAUBSolver/Core` name does not turn a
full decision Jacobian into the representation-gradient upper bound used by a
neural MGDA-UB runner.

PMGDA prediction follows Eq.8/11 and correction follows Eq.16/19 of the
[PMGDA paper](https://arxiv.org/html/2402.09492v2). Independent CPU QP/LP comparisons
validate these subproblems; the independent original full training runner has
not been obtained. MOO-SVGD separately exposes its author-form `legacy` kernel,
the alternative `fixed` kernel and `none`/`particle_l2` gradient normalization;
these settings must accompany any reported trajectory comparison.

EPO's GLPK boundary and dual tolerances are explicitly `1e-9`, matching the
accuracy settings already used by PMGDA's correction LP. Three saved dominance
states exposed slightly infeasible weights under GLPK's default tolerances;
their objective errors exceeded the independent `1e-7` gate. The same LP with
tighter backend tolerances matches 100-digit feasible-vertex optima. This changes
numerical solver accuracy while retaining the EPO formula, LP rules, post-solve
certificate, failure policy and training settings. The
[saved-state regressions](../tests/test_epo_dominance_accuracy.py) retain the
counterexamples and independently certified targets. EPO uses dual simplex
(`GLP_DUAL`): tightening primal simplex alone caused false infeasible statuses
on 41 other saved states, which dual simplex solves with the same certificate.

## EPO adjustment formula and repair

The pinned reference is the author's
[`multiMNIST/epo_lp.py`](https://github.com/dbmptr/EPOSearch/blob/19f14dd61e1d137fe157d8abada68cba8ae04f83/multiMNIST/epo_lp.py).
For finite positive losses `l` and importance weights `r`, the original formula is

```text
u_i = r_i*l_i
p_i = u_i / sum_j u_j
mu = sum_i p_i*log(m*p_i)
a_i = r_i*(log(m*p_i) - mu)
```

Let `q_i = u_i / max_j u_j`, `Q = sum_i q_i` and
`b = sum_i q_i*log(q_i)/Q`. The same formula can be evaluated as

```text
mu = log(m/Q) + b
a_i = r_i*(log(q_i) - b)
```

This removes a common constant before subtracting nearly equal floating-point
quantities. Fully balanced inputs give `q_i=1`, `mu=0` and `a_i=0` exactly, for
two, three and five objectives. The ordinary float64 path uses a normalized
weighted mean and compensated summation. Subnormal/underflowing products use
relative logs to preserve positive-domain information.

When the spread of log-weighted losses is within
`float64_epsilon**0.25*max(1, max(abs(log(l))), max(abs(log(r))))`, the same
centered expression is evaluated at 80-digit precision using the actual binary
float inputs. This is a choice of arithmetic precision. It is independent of
the LP's `eps`, does not define a balance dead band, and retains genuine
one-ULP differences. The entropy gap is quadratic near uniformity, so this
precision window also protects the branch decision at small caller-supplied
`eps`. No log clipping or automatic objective shift is introduced.

Gram construction and `Ca = (J @ J.T) @ a` can also lose a sign when terms
cancel. The implementation evaluates the same original formula with Decimal
arithmetic when a Gram or `Ca` entry is small relative to its absolute summands,
or a nonzero Jacobian row's squared norm underflows. Precision covers the
weighted-loss and Jacobian exponent spans with 80 additional decimal digits.
Gram and the full adjustment product are computed before intermediate rounding;
positive row/objective scaling precedes conversion to float64 for the LP.
An explicitly supplied `C=True` Gram matrix remains the actual matrix input.
The LP branch, constraints, GLPK settings and mathematical `1e-7` gate are
unchanged. This arithmetic repair and its saved-input regressions are described
in EPO cancellation accuracy.

The old construction at source baseline `fedd877` returned tiny nonzero negative
adjustments for `l=(0.2,0.8)`, `r=(5,1.25)`. For `J=diag(2,1)`, the default LP
therefore selected `(0,1)` instead of the correct unique optimum `(1,0)`.
The repaired construction returns zero adjustment and `(1,0)`, matching the
author source and independent computation. The LP objective is 4 at that optimum;
this is an internal LP value, not a hypervolume measurement.

The adjustment repair preserves the EPO LP objective, constraints and branching.
The later backend accuracy settings described above change numerical solution
accuracy while keeping that same mathematical LP and its acceptance rules.
Balancing/dominance/relax selection, constraints, objective, `eps=1e-4`, the
GLPK backend, time-limit handling and original-constraint certification are
retained. Default `lp_scaling=True` and positive target-ray reciprocal
mapping are retained. `lp_scaling=False` remains a raw numerical mode: on some
one-ULP near-balanced inputs GLPK neglects a tiny constraint and the existing
certificate correctly rejects its output. It is not accepted as an approximate optimum.

## CPU validation and saved-result boundary

`tests/test_epo_adjustment_numerics.py` contains 123 cases using the direct
original formula at 120-digit precision and independently assembled SciPy/HiGHS
LPs. It covers exact/near balance, 2/3/5 objectives, powers-of-two rescaling,
normalized weights, subnormal and underflowing products, both LP scaling modes,
balancing/dominance and relaxed constraints. Tiny adjustments are compared
relative to their own magnitude so a unit-scale tolerance cannot hide them.
Related algorithm, LP, backend time-limit and delivery regressions are recorded
in the CPU repair receipt.
The receipt includes both the tested host's source-byte hash and an LF-normalized
hash for comparisons with Git checkouts that convert line endings.

The existing 480-record comparison
retains its frozen configuration and source identities. Its 80 EPO records were
generated from archived `8e23cac`, not this repair. The prior input screen read
2,560,000 optimizer states; the minimum relative weighted-loss spread was about
1.09e-4 and no exact-balance or <=1e-12 candidate was found. This bounds the
observed counterexample's presence in saved data; it does not establish that a
new implementation would reproduce every trajectory. Formal results and metrics
were not replaced, and no new GPU training was started for this repair.

The frozen benchmark uses float64, 32 particles, 1,000 gradient updates, Adam,
disabled step stopping and a fixed HV reference point of 1.1 per objective. DTLZ
has three or five objectives and ten tail variables; DTLZ4 uses exponent 100.
The historical default exponent 20 is a different problem configuration. NSGA-II
uses pymoo 0.6.2 with 32 initial points/offspring, SBX probability .9/eta 15/
variable probability .5, polynomial mutation probability .9/eta 20/variable
probability `1/n`, and duplicate elimination. Its 32,032 objective-point budget
matches the gradient panel's objective-point count, not total computation.
Learning rates come from the frozen development selection; this repair does not
retune them. Full settings remain in
`evaluation-config.json`.
