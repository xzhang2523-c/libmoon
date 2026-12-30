# Power systems · Unit commitment and security-constrained unit commitment

[Problems](../../README.md#problems) · [Catalog](../PROBLEM_CATALOG.md) · [LibMOON example](../../examples/scuc.py) · [Results](#libmoon-results)

Compare six value-only policy optimization problems. The [public UC datasets](#public-uc-datasets) add flow and start-count objectives. See [NSGA-III Pareto fronts](#nsga-iii-pareto-fronts) for a comparison within each problem.

For the four original SCUC problems, select carbon prices for a mixed-integer dispatch model. Each candidate produces a schedule with hourly generator commitments, active power, reserves and preventive DC line contingency checks. For a policy $x\in[0,1]^d$, minimize $(C(x),E(x))$ or, for the speed benchmark, $(C(x),T(x))$. Here $C$ is operating cost in USD excluding the carbon charge, $E$ is CO₂ in metric tonnes and $T$ is elapsed solver time in seconds.

| Problem | Variables | Buses | Horizon | Second objective |
| --- | ---: | ---: | ---: | --- |
| [SCUC-GMLC-3D](#scuc-gmlc-3d) | 3 | 73 | 36 h | CO₂ |
| [SCUC-GMLC-36D](#scuc-gmlc-36d) | 36 | 73 | 36 h | CO₂ |
| [SCUC-RTS24](#scuc-rts24) | 3 | 24 | 6 h | CO₂ |
| [SCUC-RTS24-SPEED](#scuc-rts24-speed) | 4 | 24 | 6 h | Wall time |
| [SCUC-UCJL30](#scuc-ucjl30) | 3 | 30 | 36 h | Peak flow |
| [PGLIB-UC-RTS](#pglib-uc-rts) | 3 | Single zone | 48 h | Thermal starts |

## Getting started

Install the examples from this checkout with `pip install -e ".[value-only-ea,scuc]"`. A batch of N designs returns an N × 2 array or tensor in raw units. Use derivative-free optimizers. Each evaluation runs HiGHS on CPU and may require multiple solves. Tensors requiring gradients are rejected.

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

## Public UC datasets

The two new benchmarks use fixed hourly inputs. Download once to a directory of your choice. The [loader](../../libmoon/problem/scuc/instances.py) verifies each SHA-256 before writing or reusing a file. For offline use, copy the unchanged inputs there under the pinned filenames. Problem construction and evaluation never initiate downloads.

```python
from libmoon.problem.scuc import fetch_uc_data
from libmoon.util import get_problem

folder = "uc-data"
fetch_uc_data(folder)
p = get_problem("SCUC-UCJL30", data_dir=folder)
print(p.evaluate([[0, 0, 0], [1, 1, 1]]))
q = get_problem("PGLIB-UC-RTS", data_dir=folder)
z = q.solve([1, 1, 1], allow_incumbent=True)
print(z["cost_usd"], z["starts"], z["status"], z["mip_gap"])
```

The [inner MILP](../../libmoon/problem/scuc/commitment.py) models binary commitment, initial conditions, minimum up/down times, ramps, startup and shutdown limits, offline-duration-dependent startup charges, convex piecewise production costs, balance and spinning reserves. We check these constraints and reconstruct cost from the schedule. Both benchmarks require hard balance and reserves. Neither assigns synthetic carbon factors.

By default, HiGHS targets a 1% relative MIP gap with a 240-second budget across all security rounds per policy. Override `gap` and `seconds` in `get_problem`. A timeout normally raises `TimeoutError`. With `solve(..., allow_incumbent=True)`, a feasible incumbent can be returned with `status="time_limit"` and the actual gap. Missing incumbents and incomplete security checks still fail. The gap measures the inner scalar problem only.

For batch evaluation or a value-only optimizer, set `allow_incumbent=True` in `get_problem` to accept checked time-limited schedules. Use `solve` to inspect each gap and status. Set `LIBMOON_UC_DATA` as an alternative to passing `data_dir`.

### SCUC-UCJL30

[UnitCommitment.jl 0.4 collection](https://anl-ceeesa.github.io/UnitCommitment.jl/0.4/guides/instances/) · [Case30, January 1, 2017](https://axavier.org/UnitCommitment.jl/0.4/instances/matpower/case30/2017-01-01.json.gz) · [JSON format](https://anl-ceeesa.github.io/UnitCommitment.jl/0.4/guides/format/)

The file declares schema 0.3. It has 30 buses, 6 thermal generators, 41 lines, spinning reserves and 38 single-line outages over 36 hours. It supplies susceptances but no thermal ratings. LibMOON adds an **experimental uniform flow cap** of $120-65x_i$ MW in each 12-hour block. This policy parameter has no physical rating interpretation.

Minimize operating cost and peak absolute line flow across all hours, lines, the intact grid and all specified outages. The dispatch stays fixed across topologies. We iteratively add violated DC constraints and independently solve for voltage angles in all 39 topologies. AC voltage and generator outages are outside this model.

Please cite [UnitCommitment.jl](https://doi.org/10.5281/zenodo.4269874), the [UW Power Systems Test Case Archive](https://labs.ece.uw.edu/pstca/) and [MATPOWER](https://doi.org/10.1109/TPWRS.2010.2051168) per the upstream dataset.

### PGLIB-UC-RTS

[IEEE PES PGLib-UC](https://github.com/power-grid-lib/pglib-uc/tree/39a7f38cf4703de92f0291f0c873c2e98c789301) · [RTS-GMLC, January 27, 2020](https://raw.githubusercontent.com/power-grid-lib/pglib-uc/39a7f38cf4703de92f0291f0c873c2e98c789301/rts_gmlc/2020-01-27.json) · [Reference model](https://github.com/power-grid-lib/pglib-uc/blob/39a7f38cf4703de92f0291f0c873c2e98c789301/uc_model.py)

All 48 hours, 73 thermal units and 81 renewable units are used. The input specifies system demand and reserves without a transmission network. This is **single-zone UC**. We enforce must-run flags and ramp limits on output above minimum. With no transmission or renewable cost terms, aggregate renewable bounds are exact. We allocate renewable output in proportion to available headroom and check every unit.

LibMOON adds $5000 x_i$ USD per thermal start in each 16-hour block. Minimize original operating cost and total starts. Cost includes the source startup charges and excludes the experimental surcharge. Source files are unmodified. Credit the IEEE PES Task Force on Benchmarks for Validation of Emerging Power System Algorithms, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and [Barrows et al., The IEEE Reliability Test System: A Proposed 2019 Update](https://ieeexplore.ieee.org/document/8753693).

### Fixed-policy checks

Run the [comparison example](../../examples/uc_benchmarks.py) to reproduce the [five records](../../results/scuc/uc-benchmarks.json). Results depend on solver version and hardware load.

```bash
python examples/uc_benchmarks.py --problem both --data-dir uc-data --fetch --allow-incumbent --output checks.json
```

| Case | Constant control | Cost (USD) | Second objective | MIP gap |
| --- | ---: | ---: | ---: | ---: |
| Case30 | 120 MW | 443,538 | 90.04 MW | 0.14% |
| Case30 | 87.5 MW | 443,615 | 87.50 MW | 0.14% |
| Case30 | 55 MW | 460,557 | 55.00 MW | 0.82% |
| PGLib-UC | 0 USD/start | 1,245,042 | 17 starts | 1.50% · time limit |
| PGLib-UC | 5,000 USD/start | 1,238,300 | 7 starts | 0.79% |

The zero-surcharge run stopped at its time limit. Its incumbent was more expensive than the second schedule, so this comparison cannot establish that adding a surcharge saves money.

## NSGA-III Pareto fronts

![NSGA-III sampled fronts for six power system problems](../figures/scuc-nsga3.png)

[All evaluations](../../results/scuc/nsga3/) · [NSGA-III runner](../../examples/scuc_nsga3.py) · [Plot script](../../examples/plot_scuc_nsga3.py)

Each run uses LibMOON's native NSGA-III with seed 7 and three generations including the initial population. PGLib-UC uses six reference directions and six candidates per generation. The other problems use twelve each. Each panel shows the unique nondominated objective pairs across the entire run. The steps indicate the best observed second objective within each cost budget. The exact fronts are unknown.

| Archive | Evaluations | Front points | Time limits | Largest gap | Largest gap on front |
| --- | ---: | ---: | ---: | ---: | ---: |
| [SCUC-UCJL30](../../results/scuc/nsga3/SCUC-UCJL30.json) | 36 | 12 | 0 | 0.10% | 0.10% |
| [PGLIB-UC-RTS](../../results/scuc/nsga3/PGLIB-UC-RTS.json) | 18 | 2 | 18 | 30.87% | 0.80% |
| [SCUC-GMLC-3D](../../results/scuc/nsga3/SCUC-GMLC-3D.json) | 36 | 20 | 15 | 3.07% | 0.79% |
| [SCUC-GMLC-36D](../../results/scuc/nsga3/SCUC-GMLC-36D.json) | 36 | 20 | 5 | 0.78% | 0.73% |
| [SCUC-RTS24](../../results/scuc/nsga3/SCUC-RTS24.json) | 36 | 14 | 0 | 1.00% | 0.97% |
| [SCUC-RTS24-SPEED](../../results/scuc/nsga3/SCUC-RTS24-SPEED.json) | 36 | 4 | 1 | 7.08% | 7.08% |

The six archives contain 198 evaluations from 186 dispatch runs, including twelve shared initial schedules. Gaps refer to each policy's last inner solve. A time limit may be reported even if the final incumbent is within the requested gap. The speed problem varies the requested tolerance by design.

For Case30, the lowest-cost point used USD 443,538 at 90.04 MW peak flow. A 55 MW peak was reached for USD 458,836. PGLib-UC returned seven starts at USD 1,238,274 and six at USD 1,243,387. All 18 PGLib-UC evaluations reached their time limits. The two front schedules had gaps below 0.8%, but the other candidates include much looser bounds. These small samples cannot establish the exact cost of avoiding one start.

For paired GMLC runs, run 3D first. In the same output directory, 36D reuses the twelve verified constant-price schedules after matching the experiment settings and every hourly price. The remaining 24 candidates in each run are optimized separately. With a fresh directory, 36D solves all 36 policies. Other problems start with evenly spaced constant controls, reversing the fourth control on the timing task. Later generations can vary blocks independently.

The Case30 target gap is 0.1% in this search. PGLib-UC targets 1%. Rings mark feasible time-limited schedules. Solver tolerances can affect rankings. Compare GMLC panels on common axes and interpret the other problems separately. The timing panel uses a logarithmic scale. Its results depend on host load.

```bash
python examples/scuc_nsga3.py --problem SCUC-UCJL30 --data-dir uc-data --out my-runs
python examples/plot_scuc_nsga3.py --archives results/scuc/nsga3 --out my-plots
```

Repeat the first command for each problem name before plotting a fresh six-file directory. Use one worker for the timing problem. The plots include a summary, a page per problem and a CSV of all decisions and objective values.

## Reproduce

Run both GMLC policies from the repository root. Choose a new output directory for each run. Reduce the worker count to save memory.

```bash
python examples/scuc.py --problem both --gens 3 --workers 6 --seed 7 --out scuc-run
python examples/plot_scuc.py scuc-run --out scuc-front.png
```

To render the stored results without solving again, run `python examples/plot_scuc.py results/scuc`. Each JSON file records the decisions, raw objectives, feasibility residuals, solver status, gap and software versions. The parallel example evaluates each proposal with a fresh LibMOON problem instance. The order of the proposals is preserved. Exact values may vary with solver versions and runtime limits.

For the small case, run `python examples/scuc.py --problem SCUC-RTS24 --gens 1 --out rts24-run`.
