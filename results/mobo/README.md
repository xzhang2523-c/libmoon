# Multi-objective Bayesian optimization

[All results](../) · [Zero-order MOO](../zero-order/) · [HV curves](#hypervolume-curves) · [Caption reference](#figure-caption-reference) · [Update comparison](#psl-dirhv-ei-updates) · [Reproduction](reproduction.md)

We reran [LibMOON Figure 7](https://arxiv.org/pdf/2409.02969#page=10) on **ZDT1, RE21, VLMOP1 and VLMOP2**. For each problem, DirHV-EGO, PSL-DirHV-EI and PSL-MOBO start from the same Latin hypercube within each of five seeds. Each run has **200 function evaluations (FE)**, including the initial design.

## Hypervolume curves

![Mean hypervolume against function evaluations for three MOBO algorithms on four problems, using the upstream reference.](figures/hv-source.png)

[Full size](figures/hv-source.png) · [Vector PDF](figures/hv-source.pdf) · [Five individual seed curves](data/curves.csv) · [Final values](data/final.csv)

The curves use **(1, 1)**, the reference in the [upstream metric](https://github.com/xzhang2523/LibMOON/blob/b43d8252ec0deba940786dc7fdbb05d1728b467c/libmoon/metrics/metrics.py). The orange curve uses the original PSL-DirHV-EI training update. Each step shows the mean hypervolume (HV) after a completed batch. Shading spans one sample standard deviation across seeds 0–4. The table gives **mean ± SD at FE 200**. Higher HV is better. Bold marks the highest mean per problem.

| Problem | DirHV-EGO | PSL-DirHV-EI | PSL-MOBO |
| :-- | --: | --: | --: |
| ZDT1 | **0.66044 ± 0.00061** | 0.65830 ± 0.00024 | 0.65965 ± 0.00212 |
| RE21 | **0.83790 ± 0.00002** | 0.83269 ± 0.00023 | 0.83412 ± 0.00042 |
| VLMOP1 | 0.82934 ± 0.00021 | 0.82750 ± 0.00014 | **0.83037 ± 0.00005** |
| VLMOP2 | 0.33313 ± 0.00037 | 0.32775 ± 0.00131 | **0.33545 ± 0.00043** |

DirHV-EGO had the highest final mean on ZDT1 and RE21. PSL-MOBO had the highest final mean on VLMOP1 and VLMOP2. On VLMOP2, DirHV-EGO led at FE 137 (0.3199 versus 0.3021 for PSL-MOBO), but PSL-MOBO finished 0.00232 ahead at FE 200. These comparisons describe the five measured seeds.

## Figure caption reference

The [paper caption](https://arxiv.org/pdf/2409.02969#page=10) specifies **(1.2, 1.2)**. We recomputed HV on the **same observations** with that reference. On VLMOP2 this changes the leader to DirHV-EGO by just 0.00033 HV. The [protocol](reproduction.md#reference-points) explains the scale using the analytical ZDT1 front.

![Identical queries rescored using the reference point printed in the Figure 7 caption.](figures/hv-caption.png)

[Full size](figures/hv-caption.png) · [Vector PDF](figures/hv-caption.pdf)

| Problem | DirHV-EGO | PSL-DirHV-EI | PSL-MOBO |
| :-- | --: | --: | --: |
| ZDT1 | **1.10031 ± 0.00072** | 1.09830 ± 0.00024 | 1.09401 ± 0.00421 |
| RE21 | **1.27790 ± 0.00002** | 1.27269 ± 0.00023 | 1.27237 ± 0.00062 |
| VLMOP1 | 1.26926 ± 0.00019 | 1.26750 ± 0.00014 | **1.27023 ± 0.00006** |
| VLMOP2 | **0.77236 ± 0.00024** | 0.76772 ± 0.00131 | 0.77203 ± 0.00115 |

## PSL-DirHV-EI updates

The original training rule and the current Plus rule weight the two gradients differently. We ran 20 additional trials with the [Plus product rule](reproduction.md#psl-dirhv-ei-updates), keeping the initial points, training budget and candidate scoring fixed. Both columns use **(1.2, 1.2)** at FE 200.

| Problem | Upstream update | Plus update |
| :-- | --: | --: |
| ZDT1 | **1.09830 ± 0.00024** | 0.00000 ± 0.00000 |
| RE21 | **1.27269 ± 0.00023** | 1.03699 ± 0.04546 |
| VLMOP1 | **1.26750 ± 0.00014** | 1.25153 ± 0.00345 |
| VLMOP2 | **0.76772 ± 0.00131** | 0.74959 ± 0.00396 |

On ZDT1, all five Plus runs ended at zero HV. On RE21, all five stayed at the initial HV. We checked the [first network update](data/first-step.csv) on both problems. The Plus gradient with respect to candidate decisions was numerically zero for every ZDT1 seed and four RE21 seeds. The largest component in the remaining seed was below $2 \times 10^{-148}$. This helps explain why training stalled at initialization. The original update is isolated in the [reproduction code](../../scripts/mobo_comparison/historical.py). The default Plus solver is unchanged.

[Update curves](figures/updates.png) · [Vector PDF](figures/updates.pdf) · [Gradient check](../../scripts/mobo_comparison/probe.py)

## Reproduction

[Commands and settings](reproduction.md) · [Run experiments](../../scripts/mobo_comparison/run.py) · [Regenerate figures](../../scripts/mobo_comparison/report.py) · [Tests](../../tests/test_mobo_comparison.py)

The [archive](data/runs.npz) contains all 60 main runs and 20 update checks. The [diagnostics](data/diagnostics.csv) include repeated inputs, software versions and GP fitting warnings. L-BFGS issued at least one GP fitting warning in 54 of the 60 main runs and all 20 update checks. We kept every seed. All 16,000 objective pairs passed independent replay, and each run contained 200 distinct decision vectors.
