# Multi-objective evolutionary algorithms

All 13 methods have two implementations. Choose `backend="libmoon"` for native NumPy/SciPy search or `backend="pymoo"` (default) to reproduce the established workflow.

[**pymoo**](https://pymoo.org/) supplies the algorithms, genetic operators and survival rules for the default backend. Julian Blank, Kalyanmoy Deb and the [pymoo contributors](https://github.com/anyoptimization/pymoo/graphs/contributors) maintain the [Apache-2.0 implementation](https://github.com/anyoptimization/pymoo/blob/0.6.2/LICENSE). The default backend calls the installed package through [ask and tell](https://pymoo.org/algorithms/usage.html), maps decisions to physical bounds, counts queries and reports the observed nondominated front.

The [LibMOON engine](../libmoon/solver/moea/native.py) implements the published methods directly with [variation, sorting and hypervolume](../libmoon/solver/moea/native_ops.py), [survival rules](../libmoon/solver/moea/native_survival.py) and [C-TAEA archives](../libmoon/solver/moea/native_ctaea.py). It runs without importing pymoo or Numba. Other LibMOON modules still depend on pymoo.

## Choosing a method

The paper links identify the original authors. The class links point to the corresponding pymoo 0.6.2 source. This selection covers different search strategies without ranking them across tasks.

| Method ID | Original paper | pymoo source | Search rule |
|---|---|---|---|
| `moead` | [MOEA/D](https://doi.org/10.1109/TEVC.2007.892759) · Zhang & Li 2007 IEEE TEVC | [`MOEAD`](https://github.com/anyoptimization/pymoo/blob/0.6.2/pymoo/algorithms/moo/moead.py) | Decompose the problem into neighboring scalar subproblems. |
| `nsga2` | [NSGA-II](https://doi.org/10.1109/4235.996017) · Deb et al. 2002 IEEE TEVC | [`NSGA2`](https://github.com/anyoptimization/pymoo/blob/0.6.2/pymoo/algorithms/moo/nsga2.py) | Use dominance ranks and crowding distance. |
| `smsemoa` | [SMS-EMOA](https://doi.org/10.1016/j.ejor.2006.08.008) · Beume et al. 2007 EJOR | [`SMSEMOA`](https://github.com/anyoptimization/pymoo/blob/0.6.2/pymoo/algorithms/moo/sms.py) | Select one offspring at a time by hypervolume contribution. |
| `nsga3` | [NSGA-III](https://doi.org/10.1109/TEVC.2013.2281535) · Deb & Jain 2014 IEEE TEVC | [`NSGA3`](https://github.com/anyoptimization/pymoo/blob/0.6.2/pymoo/algorithms/moo/nsga3.py) | Spread solutions across reference directions. |
| `unsga3` | [U-NSGA-III](https://doi.org/10.1109/TEVC.2015.2459718) · Seada & Deb 2016 IEEE TEVC | [`UNSGA3`](https://github.com/anyoptimization/pymoo/blob/0.6.2/pymoo/algorithms/moo/unsga3.py) | Use niche-aware tournaments to select parents. |
| `rnsga2` | [R-NSGA-II](https://doi.org/10.1145/1143997.1144112) · Deb & Sundar 2006 GECCO | [`RNSGA2`](https://github.com/anyoptimization/pymoo/blob/0.6.2/pymoo/algorithms/moo/rnsga2.py) | Prefer solutions near aspiration points. |
| `rnsga3` | [R-NSGA-III](https://doi.org/10.1109/SSCI.2018.8628819) · Vesikar et al. 2018 SSCI | [`RNSGA3`](https://github.com/anyoptimization/pymoo/blob/0.6.2/pymoo/algorithms/moo/rnsga3.py) | Concentrate reference directions around each target. |
| `spea2` | [SPEA2](https://doi.org/10.3929/ethz-a-004284029) · Zitzler et al. 2001 ETH Zürich | [`SPEA2`](https://github.com/anyoptimization/pymoo/blob/0.6.2/pymoo/algorithms/moo/spea2.py) | Balance dominance strength with neighbor density. |
| `rvea` | [RVEA](https://doi.org/10.1109/TEVC.2016.2519378) · Cheng et al. 2016 IEEE TEVC | [`RVEA`](https://github.com/anyoptimization/pymoo/blob/0.6.2/pymoo/algorithms/moo/rvea.py) | Adapt reference vectors as objective ranges change. |
| `agemoea` | [AGE-MOEA](https://doi.org/10.1145/3321707.3321839) · Panichella 2019 GECCO | [`AGEMOEA`](https://github.com/anyoptimization/pymoo/blob/0.6.2/pymoo/algorithms/moo/age.py) | Estimate the geometry of the nondominated front. |
| `agemoea2` | [AGE-MOEA2](https://doi.org/10.1145/3512290.3528732) · Panichella 2022 GECCO | [`AGEMOEA2`](https://github.com/anyoptimization/pymoo/blob/0.6.2/pymoo/algorithms/moo/age2.py) | Estimate distances along a fitted front. |
| `ctaea` | [C-TAEA](https://doi.org/10.1109/TEVC.2018.2855411) · Li et al. 2019 IEEE TEVC | [`CTAEA`](https://github.com/anyoptimization/pymoo/blob/0.6.2/pymoo/algorithms/moo/ctaea.py) | Use separate convergence and diversity archives for constrained problems. |
| `gde3` | [GDE3](https://doi.org/10.1109/CEC.2005.1554717) · Kukkonen & Lampinen 2005 IEEE CEC | [`GDE3`](https://github.com/anyoptimization/pymoo/blob/0.6.2/pymoo/algorithms/moo/gde3.py) | Compare each differential evolution trial with its parent. |

## Run an algorithm

Install the optional dependencies with `python -m pip install '.[value-only-ea]'`. Only the pymoo implementations of AGE-MOEA and AGE-MOEA2 need Numba.

```python
from libmoon.solver.moea import solve_moea
from libmoon.util import get_problem

problem = get_problem("DTLZ2", n_obj=3)
for backend in ("libmoon", "pymoo"):
    result = solve_moea(problem, "R-NSGA-III", backend=backend, population_size=15,
                        budget=300, seed=0, reference=[1.2] * 3,
                        ref_points=[[0.2, 0.4, 0.9], [0.9, 0.4, 0.2]])
    print(result["backend"], result["hypervolume"], result["y"].shape)
```

- `reference` sets the reporting hypervolume reference. `ref_points` sets the search targets for R-NSGA-II/III. The default is one point with every coordinate equal to $1/m$ for $m$ objectives. For [callback runs](VALUE_ONLY_EA.md), specify targets in the transformed objective coordinates.
- MOEA/D requires a Das–Dennis lattice with $N=\binom{m+p-1}{p}$ directions for $p$ partitions. NSGA-III, U-NSGA-III, C-TAEA and RVEA use a matching lattice when available. At intermediate sizes the native backend selects well-separated directions from a seeded simplex sample, while pymoo uses energy directions. Both use seeded Dirichlet directions when $N<m$. Explicit `reference_partitions` must match $N$.
- R-NSGA-III reserves $m$ axis directions. For $K$ targets choose $N=m+Kq$ with an integer $q\geq 1$. For non-lattice $q$, each backend uses its own seeded construction for the local grid.
- GDE3 requires at least four continuous designs. The other methods use two-point crossover and bit-flip mutation for binary variables.

## Comparing the backends

Both backends start from the same scrambled Sobol design for a given seed. They count every evaluated row, including a partial last batch. The returned front includes all nondominated observations. Random draws, mating, duplicate handling and tie-breaking can produce different trajectories. Use the same bounds, initial design, reference point and budget for comparisons.

The native backend uses bounded simulated binary crossover and polynomial mutation on continuous designs, except for GDE3. MOEA/D updates neighbors after each child. SMS-EMOA removes the least exclusive hypervolume contributor from the last front, using a local reference of 1.1 after scaling. Native hypervolume is exact and can be expensive in many dimensions.

The [callback workflow](VALUE_ONLY_EA.md) accepts the same `backend` argument. The CLI accepts `--backend libmoon`. Checkpoints record the backend and resume it automatically. Earlier checkpoints default to pymoo. Resume cannot switch implementations.

## Constraints with C-TAEA

Supply `constraints(x)` to `solve_moea` for inequalities $g_j(x)\leq 0$. The callback receives the same physical decisions as the objective. Its output has one column per inequality, with one column by default. Set `problem.n_cons` for multiple columns. This example adds an inequality to DTLZ2.

```python
out = solve_moea(problem, "C-TAEA", backend="libmoon", population_size=15, budget=300,
                 constraints=lambda x: x[:, 0] + x[:, 1] - 1.0)
print(out["feasible"].sum(), out["point_evaluations"])
```

Every decision counts, including infeasible ones. `evaluated_g` and `feasible` cover all evaluations. Only feasible designs enter the front and hypervolume. An empty feasible set gives empty front arrays and zero hypervolume. The checkpointed `run_value_only` interface supports box bounds only.

## Search rules

### NSGA-III

For each normalized objective vector $f$ and unit direction $v$, compute the perpendicular distance $\|f-(f^\top v)v\|_2$. Assign $f$ to the nearest direction. Fill the split front by favoring the least occupied niches.

### U-NSGA-III

Use NSGA-III survival. A tournament within a niche prefers lower nondomination rank, then smaller perpendicular distance. Between niches, two feasible candidates have equal selection probability.

### R-NSGA-II

For each front, rank designs by normalized distance to each aspiration point. A design keeps its best rank across targets. An $\epsilon$-neighborhood penalty discourages nearly identical survivors.

### R-NSGA-III

Project each aspiration point onto the unit simplex. Around its projection $a$, center a local grid of directions $a+\mu(v-\bar v)$ where $\bar v$ is the grid centroid. Include the objective axes for coverage.

### SPEA2

Let $S(i)$ count the designs dominated by $i$. Raw fitness is $R(i)=\sum_{j\prec i}S(j)$. Selection also uses a density term $1/(2+\sigma_i)$ from neighbor distances. A fresh normalizer keeps each run independent.

### RVEA

For translated objectives $f$ and angle $\theta$ to the assigned vector, minimize $\|f\|_2[1+c(t/T)^\alpha\theta/\gamma]$ within the niche. Here $\gamma$ measures separation from neighboring vectors and $c$ is 1 for two objectives or $m$ otherwise. LibMOON sets the generation horizon to $T=\lceil B/N\rceil$ for budget $B$.

### AGE-MOEA

Estimate the exponent $p$ of the normalized front model $\sum_j f_j^p=1$. Use this geometry to score solutions by their spread relative to previously selected points and their distance to the ideal point.

### AGE-MOEA2

Project normalized points onto the fitted front. The distance estimate for a curved front uses a projected midpoint to approximate the path along the surface.

### C-TAEA

The convergence archive selects for feasibility and objective quality. The diversity archive fills underrepresented directions and can retain infeasible designs. The [pymoo implementation](https://github.com/anyoptimization/pymoo/blob/0.6.2/pymoo/algorithms/moo/ctaea.py) credits Ke Li's original code.

### GDE3

Form a donor $v=x_a+F(x_b-x_c)$ from distinct parents and cross it with the target. A dominating trial replaces its parent. When neither dominates, both can enter the pool for rank and crowding selection.

## Citation

Cite the original algorithm paper and [LibMOON](https://github.com/xzhang2523-c/libmoon) for both backends. For experiments using or comparing pymoo, also cite [Blank and Deb (2020)](https://doi.org/10.1109/ACCESS.2020.2990567). Report the backend, package versions, seed, population size, budget, reference geometry and constraints.

```bibtex
@article{blank2020pymoo,
  author  = {Julian Blank and Kalyanmoy Deb},
  title   = {{pymoo}: Multi-Objective Optimization in {Python}},
  journal = {IEEE Access},
  year    = {2020},
  volume  = {8},
  pages   = {89497--89509},
  doi     = {10.1109/ACCESS.2020.2990567}
}
```

[Example](../examples/moea_catalog.py) · [Native tests](../tests/test_native_moea.py) · [pymoo adapter](../libmoon/solver/moea/backend.py) · [Direct pymoo comparisons](../tests/test_moea_catalog.py) · [Full pymoo directory](https://pymoo.org/algorithms/list.html)
