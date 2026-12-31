# Multi-objective Bayesian optimization

[All results](../) · [Zero-order MOO](../zero-order/) · [Log HV difference](#log-hv-difference) · [HV curves](#hypervolume-curves) · [Caption reference](#figure-caption-reference) · [Update comparison](#psl-dirhv-ei-updates) · [Reproduction](reproduction.md)

We reran [LibMOON Figure 7](https://arxiv.org/pdf/2409.02969#page=10) on **ZDT1, RE21, VLMOP1 and VLMOP2**. All eight curves use the same Latin hypercube for each problem and seed. Each run has **200 function evaluations (FE)**, including the initial design.

## Log HV difference

![Eight paired HV gap curves. Dark hexagons mark JES.](figures/log-hv-difference.png)

[Vector PDF](figures/log-hv-difference.pdf) · [Per-seed CSV](data/log-hv-difference.csv) · [STAGE-BO and MOCOBO observations](data/coverage-runs.npz) · [JES observations](data/jes-runs.npz) · [Reproduce](reproduction.md)

**Lower is better.** Each step shows the mean gap $HV^* - HV_t$ on a logarithmic axis. Shading shows ±1 standard error across five paired seeds. We integrate the continuous front for $HV^*$ and score all observations through evaluation $t$ with the same reference **(1.2, 1.2)**. The two PSL-DirHV-EI curves use the [original and Plus updates](#psl-dirhv-ei-updates).

[JES](reproduction.md#jes) (dark hexagons) selects each batch jointly to learn the Pareto set and front. All four problems use the diagonal entropy bound (`LB2`).

[STAGE-BO](https://proceedings.mlr.press/v306/yang26af.html) targets gaps in a sampled Pareto front. [MOCOBO](https://papers.neurips.cc/paper_files/paper/2025/hash/6de2e84b8da47bb2eb5e2ac96c63d2b0-Abstract-Conference.html) optimizes coverage with a small set of designs. These two-objective problems allow only **K = 1** under the paper's $K < T$ setting, so MOCOBO minimizes the sum of the two losses. Its curve measures HV over **all** queries. It cannot show how well multiple designs complement each other.

**Mean gap ± SE at 200 evaluations**

| Method | ZDT1 | RE21 | VLMOP1 | VLMOP2 |
| :-- | --: | --: | --: | --: |
| DirHV-EGO | 0.00636 ± 0.00032 | **0.00168 ± 0.00001** | 0.00407 ± 0.00009 | 0.00975 ± 0.00011 |
| PSL-DirHV-EI | 0.00837 ± 0.00011 | 0.00688 ± 0.00010 | 0.00583 ± 0.00006 | 0.01440 ± 0.00059 |
| PSL-MOBO | 0.01265 ± 0.00188 | 0.00720 ± 0.00028 | **0.00311 ± 0.00003** | 0.01008 ± 0.00052 |
| PSL-DirHV-EI (Plus) | 1.10667 ± 0.00000 | 0.24259 ± 0.02033 | 0.02181 ± 0.00154 | 0.03252 ± 0.00177 |
| MOBO-OSD | **0.00485 ± 0.00010** | 0.01753 ± 0.00495 | 0.00345 ± 0.00003 | **0.00700 ± 0.00017** |
| STAGE-BO | 0.01382 ± 0.00073 | 0.00436 ± 0.00043 | 0.00553 ± 0.00022 | 0.01670 ± 0.00082 |
| MOCOBO (K=1) | 0.59758 ± 0.01291 | 0.11718 ± 0.00622 | 0.25405 ± 0.00704 | 0.38290 ± 0.01460 |
| JES | 0.48185 ± 0.04445 | 0.03057 ± 0.00468 | 0.14307 ± 0.00376 | 0.11519 ± 0.00498 |

**First batch with mean gap at most 0.01** (FE, including initialization). A dash means the mean never reached the threshold.

| Method | ZDT1 | RE21 | VLMOP1 | VLMOP2 |
| :-- | --: | --: | --: | --: |
| DirHV-EGO | 152 | 93 | **127** | 197 |
| PSL-DirHV-EI | 182 | 103 | 147 | — |
| PSL-MOBO | — | 148 | **127** | — |
| PSL-DirHV-EI (Plus) | — | — | — | — |
| MOBO-OSD | **142** | — | **127** | **177** |
| STAGE-BO | — | **88** | 142 | — |
| MOCOBO (K=1) | — | — | — | — |
| JES | — | — | — | — |

JES did not reach a mean gap of 0.01 on any of the four problems within 200 evaluations. On RE21, STAGE-BO reached the target first at 88 evaluations. DirHV-EGO reached it at 93 and finished with the smallest gap. MOBO-OSD reached the target 20 evaluations before DirHV-EGO on VLMOP2.

### MOBO-OSD on five-dimensional VLMOP2

![MOBO-OSD gap across ten seeds and the final front for seed 1.](osd/vlmop2.png)

The separate [NeurIPS 2025 Figure 3](https://papers.neurips.cc/paper_files/paper/2025/hash/18e780ccbd60697ea4a0184f1e680660-Abstract-Conference.html) setup uses 20 Sobol points, batches of four and reference **(1, 1)**. Over ten seeds, the mean gap fell from 0.33734 at FE 20 to 0.01388 at FE 100 and 0.00383 ± 0.00006 at FE 200. Compare runs only within the same protocol. [Per-seed CSV](osd/vlmop2.csv) · [Example](../../examples/mobo_osd.py)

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
