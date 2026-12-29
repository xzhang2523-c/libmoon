# Value-only zeroth-order MOO

The [zero-order benchmarks](../results/zero-order/README.md) cover two ways to search using objective values alone.

- **Evolutionary algorithms** use population selection. Import `solve_moea` from `libmoon.solver.zeroth_order` for [13 algorithms](MOEA_CATALOG.md) with `backend="libmoon"` or `backend="pymoo"` (default). The [callback workflow](VALUE_ONLY_EA.md) also supports Sobol sampling and separately supplied RE21/RE37 implementations.
- **Evolution strategies** estimate gradients from pairs of evaluations. Use `ZerothOrderMOO` for [ES-LS and ES-MGDA](../academic/black-box.md#es-ls-和-es-mgda).

## ES-LS and ES-MGDA

`ZerothOrderMOO` combines the existing antithetic Gaussian ES estimator with
the existing MGDA core, or fixed simplex LS weights. The optimizer receives
only objective values from `VectorValueOracle`. It never requests analytic
gradients or autograd derivatives of the objective. This is a basic ES-MGDA/LS
composition, with explicit query accounting and portable JSON state.

Use scripts from the same source snapshot as the library. These additions are
included in the current unpublished candidate; earlier local wheels have their own contents.
Top-level example scripts are obtained from the source distribution/checkout.

## Run, save, resume and inspect

```sh
python examples/zeroth_order_workflow.py --seed 23 --method mgda --directions 16 --sigma 0.05 --step-size 0.08 --query-budget 1321 --updates 13 --output ./results/zo-prefix.json
python examples/zeroth_order_workflow.py --resume ./results/zo-prefix.json --updates 27 --output ./results/zo-final.json
python examples/zeroth_order_workflow.py --verify ./results/zo-final.json
```

`--updates` requests additional updates on resume; settings and total query
budget come from the checkpoint. Output creation is exclusive: use a new path.
State includes the decision, local Gaussian RNG, configuration, oracle identity,
query counters and full decision/objective history. Loading makes no oracle call.
Verification recomputes saved values as a separate diagnostic operation; its
evaluation count is reported separately from the original search budget.

The public example reuses `CommonQuadratic(2)`'s formula on its global domain:
`f_i(x) = 0.5 * sum(diagonal * (x-center_i)**2) + 1`. This is a new zeroth-order
workflow, separate from the earlier boxed first-order preference study. It uses
no external dataset and no image model.

## Your own objective function

```python
import numpy as np
from libmoon.solver.zeroth_order import VectorValueOracle, ZerothOrderMOO

def values(x):  # x: (1, 2), returns the complete objective vector: (1, 2)
    return np.stack([(x**2).sum(-1), ((x-1)**2).sum(-1)], axis=1)

oracle = VectorValueOracle(values, n_var=2, n_obj=2,
                           identity="my-global-objectives.v1", query_budget=1000)
solver = ZerothOrderMOO(oracle, [0.3, -0.4], seed=7, directions=16, method="mgda")
solver.run(20)
solver.save("./results/custom-zo.json")
restored = ZerothOrderMOO.load("./results/custom-zo.json", values,
                             expected_oracle_id="my-global-objectives.v1")
print(restored.summary())
```

The function must be deterministic, finite and defined for all Gaussian probe
locations in R^n. The identity names its formula, parameters and output meaning;
reusing a string for a changed function is the caller's responsibility. No
arbitrary objective code is serialized. Noisy/stateful external oracles require
their own state contract and are outside this first saved-state workflow.

## Query and boundary semantics

For P directions one update uses `2P` complete-vector search calls plus one
complete-vector reporting call at the new iterate. Initialization costs one
reporting call. Thus K updates use `1 + K*(2P+1)` vector queries; returned scalar
values equal that count times m. If objectives are billed separately, that is
a different oracle cost model. The solver checks budget before starting a full
update. The 40-update example uses 1321 vector queries, returning 2642 values.

The estimator is the existing Gaussian two-point estimator. It uses the same
sampled directions for every objective, including the original 1/(2*sigma*P)
normalization. Probes are **unclipped**. Optional `bounds=(lower, upper)` project
iterates only; the value function must still accept probes outside that box.
This avoids silently changing the estimator through boundary clipping. Functions
that cannot be queried outside their feasible set need a different estimator.

`method="ls"` accepts fixed nonnegative weights summing to one. They are
scalarization weights, not target rays. MGDA obtains simplex coefficients from
the estimated multi-objective Jacobian. A finite noisy gradient estimate and a
small direction do not certify Pareto optimality or preference satisfaction.

The unchanged legacy estimator draws from NumPy's global RandomState. This
wrapper swaps in its saved local state during the serial estimator call and
restores the caller's stream afterward. Concurrent threads must not call this
legacy RNG path. CPU is the intended execution mode for this small value-only
workflow; objective evaluation may be expensive in other applications, and its
own costs should be reported separately.

## Two-problem finite query panel

`FiniteValueRun` provides VLMOP2 with two variables and the two-objective common
quadratic, using their existing decision boxes `[-1,1]^2` and `[-3,3]^2`.
The global formulas remain valid for unclipped Gaussian probes. Every attempted
vector call consumes budget; only observed points inside the decision box enter
the archive. The fixed minimization references are `[1.1,1.1]` and `[30,30]`.
The paired methods start at the first same-seed scrambled Sobol point.

```sh
python examples/zeroth_order_panel.py --problem vlmop2 --method es_mgda --seed 901 --query-budget 2000 --pause-at-queries 991 --output results/zo-panel-prefix.json
python examples/zeroth_order_panel.py --resume results/zo-panel-prefix.json --output results/zo-panel-final.json
python examples/zeroth_order_panel.py --verify results/zo-panel-final.json
```

Choose `--method sobol` and a new output path for the control, or `--problem
convex2` for the quadratic. Resume preserves the original problem, method, seed,
query cap, complete attempted-query ledger and RNG; it invokes no oracle on load.
`--pause-at-queries` stops at a complete algorithm boundary and can exceed the
requested pause index by the remainder of that update. It never exceeds the cap.

The 2026-10-24 panel used seeds 901/902/903, ES P=16, sigma=.05 and step=.08.
Six ES paths each used 60 updates / 1,981 queries; six Sobol controls used 2,000
queries each: 23,886 search/report calls, returning 47,772 scalar components.
All twelve paths continued their own saved prefixes in fresh processes, with
no repeated prefix. A separate 23,886-value diagnostic replay and independent
archive/HV calculation passed; the largest HV arithmetic difference was 7 ULP.
No analytic objective gradient was used by search.

At the common 1,981-query index, mean HV +/- sample SD across three seeds was:

| Problem | ES-MGDA | Sobol |
|---|---:|---:|
| vlmop2 | 0.274652 +/- 0.057303 | 0.545881 +/- 0.000258 |
| convex2 | 819.515076 +/- 8.249478 | 840.458835 +/- 0.250578 |

Sobol had higher observed-archive HV on both problems under these fixed settings.
This comparison measures queried solution-set coverage; single-trajectory MGDA
does not itself target that coverage objective. No settings were tuned after the
results, and no Pareto-optimality or general method-ranking claim is made.
See the dated evidence summary.
