# DOMOO for offline Pareto set learning

[Paper](https://github.com/YaolinWen/DOMOO/blob/6413be124a2f21b4059d591268f9802dd0882ceb/paper/paper.pdf) · [Authors' repository](https://github.com/YaolinWen/DOMOO) · [Implementation](../libmoon/solver/psl/domoo.py) · [Example](../examples/domoo.py) · [Tests](../tests/test_domoo.py)

Use DOMOO when you have a fixed table of designs and losses. It learns a map from trade-off weights to designs. Training and selection use only the table. A final evaluation on the real system requires a separate decision and budget.

## Run a small example

From the repository root with LibMOON+ installed, run `python examples/domoo.py`. The example constructs a fixed VLMOP2 table, trains on it and checks eight selected designs against the analytic objectives after selection.

```python
import numpy as np
from libmoon.solver.psl import DOMOO

x = np.linspace(-1, 1, 128)[:, None]
y = np.column_stack(((x - 0.5)**2, (x + 0.5)**2))
model = DOMOO(bounds=[[-1.], [1.]], seed=2).fit(x, y)
decisions = model.predict([[0.2, 0.8], [0.8, 0.2]])
result = model.select(8, pool_size=64)
print(result["x"], result["y_pred"], result["source"])
```

| Input or output | Meaning |
| --- | --- |
| `bounds` | Two length-`d` vectors, lower followed by upper. Continuous box constraints only. |
| `X`, `Y` | Paired `N × d` designs in physical units and `N × m` losses to minimize. Convert rewards to losses first. |
| `predict(preferences)` | One design per nonnegative vector summing to one. Larger weights penalize the associated objective more. |
| `select(count)` | Two candidate pools. The first `floor(count / 2)` slots use greedy shifted offline IGD. The remainder maximize incremental predicted HV. |
| `surrogate_candidates` | Optional precomputed surrogate designs in physical units. Their row count sets the size of both pools. Omit `pool_size` when supplying them. |
| `reference` | Optional HV reference in the original loss units. The default is 1.1 per normalized objective. |
| `x`, `y_pred`, `source` | Selected designs, surrogate estimates in original units, and origin of each candidate. True loss and nondominance remain unverified until evaluation. |

## Implementation choices

This CPU implementation follows Algorithm 1 of Zhu, Wen, Xia et al. Each objective has its own predictor. A contrastive energy model compares nondominated offline examples with noisy Langevin samples that ascend predicted utility. Utility is the negative mean normalized loss. A small quadratic penalty regularizes energy magnitude.

The default schedule uses 100 predictor epochs, 50 energy epochs and 42 Langevin steps. The set model takes 200 steps with inverse-gap weights from the offline front, 200 with Dirichlet samples and 100 with risk-controlled preference gradients. The outer loss is augmented Tchebycheff. See the [equations](../academic/psl.md#domoo).

The default widths are 128 for the predictors and set model and 64 for the energy model. Appendix E uses larger predictors and energy networks (2048 and 512). The implementation clips the risk multiplier to `[0, risk_scale]` and projects updated preferences onto the simplex. If calibration cannot separate the two energies, it uses a constant `risk_scale`. The second pool defaults to NSGA-II on the fitted predictors. Pass an external pool to reuse precomputed designs.

These choices let the example run without the authors' Off-MOO-Bench data, task-specific encoders or pretrained archives. The existing multi-seed online PSL tables use a different information budget.
