# Zero-order multi-objective optimization

[All results](../) · [ES curves](#hypervolume-curves) · [MOEA curves](#evolutionary-algorithms) · [Objective pairs](#objective-pairs) · [Final iterates](#final-iterates) · [Reproduction](reproduction.md)

Both solver families use objective values alone. ES-LS and ES-MGDA estimate gradients from paired evaluations. MOEA/D, NSGA-II and SMS-EMOA select candidates from a population. Compare hypervolume within each study because the budgets and reference points differ.

## Evolutionary algorithms

[MOEA/D, NSGA-II and SMS-EMOA](../moea/README.md) started from the same 45 designs for each seed on ZDT1, VLMOP2 and three-objective DTLZ2. Each run used **1,800 evaluations**, including the initial population. The curves show the mean and one sample standard deviation over five seeds.

![Archive hypervolume for MOEA/D, NSGA-II and SMS-EMOA on ZDT1, VLMOP2 and DTLZ2](../moea/hypervolume.png)

[Five-seed table](../moea/README.md#hypervolume) · [Per-seed measurements](../moea/hypervolume.csv) · [Reproduction](../moea/README.md#reproduction)

## Evolution strategies

We compared **ES-LS**, **ES-MGDA** and scrambled **Sobol** sampling on four two-objective minimization problems. Each method used the same first eight points and **5,448 function evaluations per seed**. We ran seeds 0–4. Sobol continues sampling without using the observed values.

### Hypervolume curves

![Mean archive hypervolume and one sample standard deviation across five seeds on ZDT1, RE21, VLMOP1 and VLMOP2.](figures/hv.png)

[Full size](figures/hv.png) · [Vector PDF](figures/hv.pdf) · [Individual curves](data/curves.csv) · [Final values by seed](data/final.csv)

**Archive hypervolume (HV)** measures the area covered by all observations up to each checkpoint, including the probes. We use the reference point $(1,1)$. A pair contributes positive area only if both objectives are below 1. The bands show one sample standard deviation, clipped at zero. The table reports the mean ± sample SD at the full budget. Bold marks the largest mean in each row.

| Problem | ES-LS | ES-MGDA | Sobol |
| :-- | --: | --: | --: |
| ZDT1 | **0.62485 ± 0.01452** | 0.01920 ± 0.04292 | 0.00656 ± 0.01049 |
| RE21 | **0.80885 ± 0.01878** | 0.68735 ± 0.05696 | 0.80036 ± 0.00750 |
| VLMOP1 | **0.82401 ± 0.00029** | 0.81706 ± 0.00619 | 0.63241 ± 0.00541 |
| VLMOP2 | **0.26216 ± 0.03702** | 0.26018 ± 0.01332 | 0.14851 ± 0.00355 |

ES-LS had the highest mean archive HV on all four problems. On VLMOP2 the difference between the ES methods was only 0.00198, smaller than either method’s seed-to-seed SD. The ranking changes when we evaluate just the points returned at the last step.

### Objective pairs

![Seed 0. The top row shows nondominated queries for all three methods. The bottom row shows the eight final points from each ES solver on the same axes.](figures/fronts.png)

[Full size](figures/fronts.png) · [Vector PDF](figures/fronts.pdf) · [Nondominated pairs](data/fronts.csv) · [Final points](data/returned.csv)

Each column uses the same axes in both rows. The top row shows the distinct nondominated pairs for each method on seed 0. The bottom row shows **all eight final iterates** from each ES method, including dominated points and overlaps. Sobol has no terminal iterates. The gray line shows the analytical Pareto front where available. We include points outside the HV reference box in the plots.

### Final iterates

We score one final point from each of the eight starts with the same HV reference. Each row summarizes the five seed-level scores.

| Problem | ES-LS | ES-MGDA |
| :-- | --: | --: |
| ZDT1 | **0.51816 ± 0.01496** | 0.00000 ± 0.00000 |
| RE21 | **0.74744 ± 0.01312** | 0.62047 ± 0.05767 |
| VLMOP1 | **0.77989 ± 0.00003** | 0.74409 ± 0.02236 |
| VLMOP2 | 0.05006 ± 0.00381 | **0.17896 ± 0.01540** |

- **VLMOP2** highlights the difference between finding solutions and retaining them. Of the 40 ES-LS final points, 32 had one objective below 0.01. They clustered near the two ends of the front. ES-MGDA retained more coverage in the middle and achieved higher final-iterate HV on all five seeds.
- **ZDT1** exposed a failure of ES-MGDA under these settings. Four of five runs never achieved positive archive HV. Across all 40 final points, the first objective stayed below 0.0013 while the second remained above 1.22. This explains the zero final-iterate HV.

### Reproduction

[Settings and commands](reproduction.md) · [Raw queries](data/runs.npz) · [Runner](../../scripts/zero_order_comparison/run.py) · [Analysis](../../scripts/zero_order_comparison/report.py) · [Tests](../../tests/test_zero_order_comparison.py)

The [MOBO benchmark](../mobo/) uses the same four problems with a different initial design and a budget of 200 evaluations. Compare methods within each report.
