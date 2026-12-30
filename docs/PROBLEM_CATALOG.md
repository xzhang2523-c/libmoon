# Problem catalog

[49 synthetic benchmarks](#synthetic-benchmarks) · [3 STCH-Set problems](MANY_OBJECTIVE_WORKFLOW.md#stch-set) · [16 engineering benchmarks](#engineering-benchmarks) · [6 power system problems](problems/scuc.md) · [4 federated problems](problems/federated.md) · [Normalization](#objective-normalization) · [Validation](#validation)

Pass a name to [`get_problem`](../libmoon/util/problems.py). Synthetic and RE
names are case-insensitive. For the vector benchmarks, each row of `x` holds one design in physical
coordinates. Both NumPy and PyTorch return one row per design and one column
per objective. All 74 vector benchmarks minimize their objectives. The six [UC and SCUC problems](problems/scuc.md) use raw units and support value-only evaluation.

```python
import numpy as np
from libmoon.util import get_problem

p = get_problem("RE35")
x = (p.lbound + p.ubound) / 2
print(p.evaluate(x))                         # normalized objectives
print(get_problem("RE35", normalize=False)(x))  # raw objectives
pf = p.get_pf()                             # full normalized reference front
assert pf.shape == (1500, 3)
assert np.all((0 <= pf) & (pf <= 1))
```

## Federated multi-objective learning

The four [DREAM image benchmarks](problems/federated.md) return training protocols through `get_problem`.
They minimize one cross-entropy per task, with equal weight for each participating client.
Use `partition` for the client indices, `losses` for differentiable task losses and `evaluate` for held-out metrics.
See the [CPU example](../examples/federated.py) and [recorded comparison](problems/federated.md#multi-mnist-results).

## Synthetic benchmarks

Synthetic problems return the **standard objectives by default**.
The table gives the dimensions used by `get_problem(name)` with no overrides.
Use `n_var` for the decision dimension and `n_obj` for scalable problems.
For three or more objectives, an explicit `n_obj` selects the
[ManyObjective interface](MANY_OBJECTIVE_WORKFLOW.md).

| Names | Default variables | Default objectives | Details |
| --- | ---: | ---: | --- |
| ZDT1–4, ZDT6 | 10 | 2 | ZDT3 has five disconnected intervals. ZDT4 uses mixed variable bounds. |
| ZDT5 | 80 bits | 2 | 30 leading bits and ten five-bit blocks. Use `n_var=30+5*b` for $b\geq1$ blocks. |
| VLMOP1–2 | 10 | 2 | Quadratic and exponential objective pairs. |
| DTLZ1–4 | 10 | 3 | With $m\geq3$ explicitly requested, DTLZ1 uses $m+4$ variables and DTLZ2–4 use $m+9$. |
| DTLZ5–6 | 12 | 3 | $m+9$ variables and degenerate fronts. |
| DTLZ7 | 22 | 3 | $m+19$ variables and disconnected regions. |
| MaF1 | 10 | 3 | Inverted simplex with $m+9$ variables for explicit $m\geq3$. |
| MaF2–6 | 12 | 3 | $m+9$ variables. MaF4 and MaF5 use objective-specific powers of two. |
| MaF7 | 22 | 3 | $m+19$ variables. |
| MaF8–9 | 2 | 10 | Polygon distances, with $m\geq3$. |
| MaF10–12 | 12 | 3 | WFG1, WFG2 and WFG9 transformations with $k=m-1$ and ten distance variables. |
| MaF13 | 5 | 3 | At least five variables and three objectives. |
| MaF14–15 | 60 | 3 | $20m$ variables, with two subcomponents per group. |
| WFG1–9 | 24 | 3 | $k$ position variables and 20 distance variables by default. |
| UF1–7 | 30 | 2 | CEC 2009 unconstrained problems. UF5 has 21 distinct front points. |
| UF8–10 | 30 | 3 | At least five variables. UF9 has a disconnected front. |

```python
from libmoon.solver.moea import solve_moea
from libmoon.util import get_problem

wfg = get_problem("WFG2", n_obj=5, k=8, n_var=28)
front = wfg.get_pf(256, seed=0)
assert front.shape == (256, 5)

binary = get_problem("ZDT5")
result = solve_moea(binary, "NSGA-II", budget=200, population_size=20)
```

- WFG inputs satisfy $0\leq x_i\leq 2i$ with one-based indices.
  Choose a positive multiple of $m-1$ for `k`. The default is four for
  two objectives and $2(m-1)$ otherwise. WFG2, WFG3 and MaF11 require an
  even number of distance variables.
- ZDT5 accepts only binary values. The in-memory MOEA/D, NSGA-II and
  SMS-EMOA interface uses two-point crossover and bit flips. ZDT5 has
  31 distinct front points and no continuous gradient.
- MaF9 separates the objective calculation from polygon repair. For a NumPy
  population use `p.invalid_mask(x)` and `p.repair(x, seed=0)` before evaluation
  to resample designs in excluded polygons. MaF14–15 follow the
  [PlatEMO group sizes](https://github.com/BIMK/PlatEMO/tree/master/PlatEMO/Problems/Multi-objective%20optimization/MaF)
  with floor rounding. MaF10–12 follow the continuous WFG transformations.
- Use `get_pf(n_points)` for a reference sample. Request at least the number
  of objectives for scalable problems. Discrete fronts return at most the
  number of distinct reference rows.

## Engineering benchmarks

The [RE suite](https://arxiv.org/abs/2009.12867) by Tanabe and Ishibuchi
includes 16 problems. The Python implementation and the reference fronts
follow the [authors' repository](https://github.com/ryojitanabe/reproblems/tree/7876b4e465eac381a256e461d1310b8bb2b92846).
The bundled [MIT license](../libmoon/third_party/reproblems/LICENSE.txt)
covers the adapted formulas and reference data.

| Name | Design | Variables | Objectives | Reference rows |
| --- | --- | ---: | ---: | ---: |
| RE21 | Four-bar truss | 4 | 2 | 1,000 |
| RE22 | Reinforced concrete beam | 3 | 2 | 1,000 |
| RE23 | Pressure vessel | 4 | 2 | 1,000 |
| RE24 | Hatch cover | 2 | 2 | 1,000 |
| RE25 | Coil spring | 3 | 2 | 1,000 |
| RE31 | Two-bar truss | 3 | 3 | 1,500 |
| RE32 | Welded beam | 4 | 3 | 1,500 |
| RE33 | Disc brake | 4 | 3 | 1,500 |
| RE34 | Vehicle crashworthiness | 5 | 3 | 1,500 |
| RE35 | Speed reducer | 7 | 3 | 1,500 |
| RE36 | Gear train | 4 | 3 | 28 |
| RE37 | Rocket injector | 4 | 3 | 1,500 |
| RE41 | Car side impact | 7 | 4 | 2,000 |
| RE42 | Marine vessel | 6 | 4 | 1,999 |
| RE61 | Water resources | 3 | 6 | 2,999 |
| RE91 | Stochastic car side impact | 7 | 9 | 4,500 |

RE dimensions are fixed. The factory ignores `n_var` for these problems.
Where applicable the last objective aggregates constraint violations.
RE22, RE23, RE25, RE35 and RE36 use discrete choices or rounding. Gradient
methods cannot optimize a rounded coordinate through its zero derivative.
RE22 raises an error at zero beam width and RE33 at equal radii, where the
formulas divide by zero.

RE91 draws four independent normal variates per row. By default `seed=0`
replays the same noise sequence on every batch. Row order therefore matters.
Pass `seed=None` for fresh noise or a different integer for a reproducible
replicate. This does not change the global NumPy RNG or the reference front.

## Objective normalization

**Only RE problems normalize by default.** Pass `normalize=False` for raw
values. For each objective $j$, the complete bundled approximation $P$
defines fixed raw bounds, exposed as `p.ideal` and `p.nadir`.

$$
a_j=\min_{y\in P} y_j,\qquad b_j=\max_{y\in P} y_j,\qquad
\widehat f_j(x)=\frac{f_j(x)-a_j}{b_j-a_j}.
$$

Each reference column spans $[0,1]$. The scale stays fixed across batches,
seeds and front subsamples. A new design can lie outside that range because
the reference front is approximate. The evaluator preserves those differences
without clipping. Keep the hypervolume reference point in the same units
as the evaluated objectives.

```python
import numpy as np
from libmoon.util import get_problem

raw = get_problem("RE61", normalize=False)
p = get_problem("RE61")
sample = raw.get_pf(64, seed=3)
np.testing.assert_allclose(p.normalize_objectives(sample), p.get_pf(64, seed=3))
np.testing.assert_allclose(p.denormalize_objectives(p.get_pf()), raw.get_pf())
```

The RE data files are the authors' `reference_points_RE*.dat` files bundled
as text. Their column extrema can differ from separately published ideal
and nadir estimates. The [MOBO](../results/mobo/README.md) and
[zero-order](../results/zero-order/README.md) scripts retain the original
[RE21 scale](../scripts/mobo_comparison/problems.py) for reproducibility.
In those runs the first normalized objective had an extra factor of 0.5.
New RE21 evaluations use the same convention as the other 15 problems.

For synthetic problems, `normalize=True` explicitly requests front-based
scaling using the family's geometry. Leave this option unset for comparisons
with standard benchmark implementations.

## Validation

The [synthetic tests](../tests/test_extended_synthetic.py) check PyTorch and
NumPy agreement, compare with pymoo and [MOEA Framework](https://moeaframework.org/javadoc/org/moeaframework/problem/MaF/package-summary.html)
and exercise MaF14–15 on known designs. The
[engineering tests](../tests/test_re_benchmarks.py) check the 25,526
reference rows, raw values from the authors' Python code and inverse scaling.
The factory also retains `MOKL`, `regression` and `moogaussian` as separate
entries outside these two suites.

Check solver-specific requirements in the [support matrix](SUPPORTED_USER_WORKFLOWS.md).
The following comparison used only four tasks.

## Completed formal comparison

| Task | Decision variables | Objectives | Completed method/seed coverage |
| --- | ---: | ---: | --- |
| ZDT1 | 30 | 2 | 6 methods × 10 final seeds |
| ZDT2 | 30 | 2 | 6 methods × 10 final seeds |
| VLMOP2 | 2 | 2 | 6 methods × 10 final seeds |
| DTLZ2 | 10 | 2 | 6 methods × 10 final seeds |

The methods are LS, Tche, MGDA, EPO, PMGDA and NSGA-II. The
240-run result overview（历史材料未随本快照提供） records their
quality and scope. All four tasks are bi-objective. These results therefore do
not establish many-objective scaling, broad engineering-problem performance,
or support for general constraints. The earlier ZDT3 and VLMOP1 studies have
their own source snapshots and protocols; do not pool them into this table.
