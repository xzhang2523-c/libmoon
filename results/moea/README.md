# Multi-objective evolutionary algorithms

[All results](../README.md) · [Zero-order MOO](../zero-order/README.md) · [Solver interface](../../docs/VALUE_ONLY_EA.md) · [Example](../../examples/moea.py) · [Per-seed HV](hypervolume.csv)

We compared [MOEA/D](https://ieeexplore.ieee.org/abstract/document/4358754), [NSGA-II](https://ieeexplore.ieee.org/abstract/document/996017) and [SMS-EMOA](https://www.sciencedirect.com/science/article/pii/S0377221706005443) at the same evaluation budget. Each algorithm used only objective values.

## Hypervolume

![Mean hypervolume and sample standard deviation over five paired seeds on ZDT1, VLMOP2 and DTLZ2](hypervolume.png)

Each line traces the mean hypervolume of all evaluated solutions up to that point. Shading shows one sample standard deviation across seeds. The curves use 40 checkpoints, one every 45 evaluations. Initial samples count toward the budget.

| Method | ZDT1 ↑ | VLMOP2 ↑ | DTLZ2 ↑ |
| --- | ---: | ---: | ---: |
| MOEA/D | 0.78193 ± 0.02050 | 0.29100 ± 0.02311 | 1.08347 ± 0.02211 |
| NSGA-II | **0.80054 ± 0.04309** | **0.29322 ± 0.00316** | 1.06997 ± 0.01196 |
| SMS-EMOA | 0.79146 ± 0.05975 | 0.29223 ± 0.00534 | **1.12184 ± 0.01278** |

Bold marks the largest mean at 1,800 evaluations. On VLMOP2 the means differ by just 0.00222 across all three methods. On DTLZ2, SMS-EMOA finished 0.03837 above MOEA/D. These are descriptive comparisons across five seeds. Compare scores within each column because the dimensions and reference points differ.

| Problem | Decision variables | Objectives | HV reference |
| --- | ---: | ---: | --- |
| ZDT1 | 10 | 2 | (1.1, 1.1) |
| VLMOP2 | 10 | 2 | (1, 1) |
| DTLZ2 | 12 | 3 | (1.2, 1.2, 1.2) |

## Reproduction

Run these commands from the checkout root in a fresh environment. The output directory must be new.

```sh
python -m pip install ".[value-only-ea]"
python examples/moea.py --output build/moea
```

The [script](../../examples/moea.py) writes the plot and the CSV. The recorded run used Python 3.12, NumPy 1.26.4, SciPy 1.14.1 and pymoo 0.6.2. For each problem and seed (0–4), all three algorithms started from the same 45 scrambled Sobol points, scaled to the problem bounds. There were 45 runs and 81,000 evaluated objective vectors in total.

* MOEA/D uses a Tchebycheff decomposition with 44 lattice partitions for two objectives and 8 for three.
* NSGA-II selects by nondominated rank and crowding distance.
* SMS-EMOA generates one offspring per update and removes the smallest hypervolume contributor in the last front. Its internal selection reference is separate from the fixed reporting references above.

See [the mathematical definitions](../../academic/black-box.md#moead) and [checkpoint recovery](../../docs/VALUE_ONLY_EA.md) for implementation details.
