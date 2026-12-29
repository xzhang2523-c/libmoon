# Power systems · Security-constrained unit commitment

[Problems](../../README.md#problems) · [Catalog](../PROBLEM_CATALOG.md) · [LibMOON example](../../examples/scuc.py) · [Results](#libmoon-results)

Select carbon prices for a mixed-integer dispatch model. Each candidate produces a schedule with hourly generator commitments, active power, reserves and preventive DC line contingency checks. Minimize both outputs. The first objective is operating cost in USD, excluding the carbon charge. The second is either CO₂ in metric tonnes or elapsed solver time in seconds.

| Problem | Variables | Buses | Horizon | Second objective |
| --- | ---: | ---: | ---: | --- |
| [SCUC-GMLC-3D](#scuc-gmlc-3d) | 3 | 73 | 36 h | CO₂ |
| [SCUC-GMLC-36D](#scuc-gmlc-36d) | 36 | 73 | 36 h | CO₂ |
| [SCUC-RTS24](#scuc-rts24) | 3 | 24 | 6 h | CO₂ |
| [SCUC-RTS24-SPEED](#scuc-rts24-speed) | 4 | 24 | 6 h | Wall time |

## Getting started

From the repository root, run `python -m pip install -e ".[value-only-ea,scuc]"` or install the bundled wheel with `python -m pip install "packages/libmoon-0.2.2-py3-none-any.whl[value-only-ea,scuc]"`. Inputs are real vectors in the unit box. A batch of N designs returns an N × 2 array or tensor in raw units. Use derivative-free optimizers. Each evaluation runs HiGHS on CPU and may require multiple solves. Tensors requiring gradients are rejected.

```python
import numpy as np
from libmoon.solver.moea import solve_moea
from libmoon.util import get_problem

p = get_problem("SCUC-GMLC-36D")
prices = np.array([0, 3, 6, 9, 12, 15, 18, 22, 28, 40, 60, 100])
initial = np.repeat(np.sqrt(prices[:, None] / 100), p.n_var, axis=1)
run = solve_moea(p, "nsga2", population_size=12, budget=36, seed=7,
                 initial_design=initial, reference=[5_000_000, 120_000])
print(run["y"])  # Nondominated cost and emissions pairs across all evaluations
```

Switch to `SCUC-GMLC-3D` for the block policy. Call `p.solve(x)` for a single verified schedule. Each feasible policy yields one schedule, and its objectives give one point in the plot. The exact Pareto front is unknown.

## SCUC-GMLC-3D

Repeat each of three prices for 12 consecutive hours. The hourly charge is 100 times the squared input in USD/t. The inner objective adds the hourly carbon charges to operating cost. Generation remains hourly for both GMLC variants.

## SCUC-GMLC-36D

Use one independent price per hour with the same squared mapping. Repeating each 3D input twelve times gives the equivalent 36D policy. Example runs use the same twelve constant-price initial policies and seed 7.

## LibMOON results

![LibMOON SCUC Pareto fronts for three block prices and 36 hourly prices](../figures/scuc-front.png)

LibMOON tested both policies with NSGA-II on the same 36-hour window. At a budget of USD 3.85 million, 36D cut emissions by 3,592 t relative to 3D. At a budget of USD 3.95 million, 3D cut emissions by 2,307 t relative to 36D. These are sampled fronts from one seed.

| Carbon price policy | Verified schedules | Nondominated points | Lowest cost (USD) | Lowest CO₂ (t) | Hypervolume ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3D · 12-hour blocks | 36 | 24 | 3,614,529 | 62,043 | 71.513 |
| 36D · Hourly | 36 | 23 | 3,624,188 | 62,043 | 71.391 |

LibMOON's `solve_moea` runs NSGA-II through its pymoo backend. It evaluated 12 constant prices first, then proposed two batches of 12 policies for each dimension. Both runs used seed 7 and the same initial dispatches. The archive includes all 36 evaluations per run. Each underlying HiGHS solve targeted a 1% relative gap, with a 25-second limit per round of line constraint generation.

Blue circles show the 3D policies and orange diamonds show the 36D policies. Each step gives the lowest observed emissions within a cost limit. The lower panel subtracts the 3D emissions from the 36D emissions. Orange below zero favors hourly prices. Blue above zero favors block prices.

The two minima can come from different schedules. Hypervolume uses a common reference of USD 5 million and 120 kt CO₂. The table expresses it in million USD × kt, dividing the raw output by 10⁹. A larger value indicates more coverage within this reference region. One seed and one 36-hour window cannot establish a general advantage. Small differences may reflect solver tolerances.

[3D evaluations](../../results/scuc/SCUC-GMLC-3D.json) · [36D evaluations](../../results/scuc/SCUC-GMLC-36D.json) · [Plot script](../../examples/plot_scuc.py)

### Network and data

Both problems use the [RTS-GMLC input files](https://github.com/GridMod/RTS-GMLC/tree/3ece0d3725c844056132393ee252b3083dd4eab4/RTS_Data) from DOE/NREL/ALLIANCE. The package includes the July 25–26, 2020 day-ahead window, starting with period 1 and ending with period 12. See the [data notice](../../libmoon/problem/scuc/data/README.md). There are 158 device records, 74 with commitment states. The model uses three incremental heat-rate segments, warm starts for startup fuel, regional spinning reserves, simplified solar thermal storage and a battery. Hydro is bounded by hourly forecasts. The model checks all 120 single AC branch outages, including island balances. DC1, generator outages and voltage limits are excluded.

## SCUC-RTS24

The small case uses [PYPOWER RTS-24](https://github.com/rwl/PYPOWER/blob/master/pypower/case24_ieee_rts.py) with 32 active generators and 38 AC branches. Each input sets a two-hour price of 130 times the input in USD/t. Load multipliers, emission rates, ramp rates, minimum durations and reserve requirements are experimental assumptions. The model uses a linear approximation of online cost. Do not compare absolute costs across systems.

## SCUC-RTS24-SPEED

Keep the three RTS-24 prices and set the solver's target relative gap to 10 raised to the power of (−3 + 2 x₄). The second objective measures elapsed solve time, including constraint separation and verification. It is noisy. Compare repeated runs on the same hardware with controlled load.

## Reproduce

Run both GMLC policies from the repository root. Choose a new output directory for each run. Reduce the worker count to save memory.

```bash
python examples/scuc.py --problem both --gens 3 --workers 6 --seed 7 --out scuc-run
python examples/plot_scuc.py scuc-run --out scuc-front.png
```

To render the stored results without solving again, run `python examples/plot_scuc.py results/scuc`. Each JSON file records the decisions, raw objectives, feasibility residuals, solver status, gap and software versions. The parallel example evaluates each proposal with a fresh LibMOON problem instance. The order of the proposals is preserved. Exact values may vary with solver versions and runtime limits.

For the small case, run `python examples/scuc.py --problem SCUC-RTS24 --gens 1 --out rts24-run`.
