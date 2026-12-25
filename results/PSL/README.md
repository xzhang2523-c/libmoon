# Pareto set learning

[All results](../) · [HyperNet vs LORPMAN](#hypernet-vs-lorpman) · [Mapping](#preference-mapping) · [Hypervolume](#six-seed-hypervolume) · [Training](#training-progress) · [Reproduce](reproduction.md) · [VLMOP2](#vlmop2) · [DOMOO (offline PSL)](../../docs/DOMOO.md)

## HyperNet vs LORPMAN

[HyperNet](https://arxiv.org/abs/2010.04104) generates the full target network for each preference. [LORPMAN](https://proceedings.mlr.press/v235/chen24x.html) mixes two low-rank updates with shared weights. Each point below averages **six independently trained models** at the same input preference. Blue circles show HyperNet and orange diamonds show LORPMAN.

![Six-seed mean test losses on MultiMNIST and Multi-Fashion-MNIST. The shaded regions show variation across seeds.](figures/objectives.png)

[Full size](figures/objectives.png) · [Vector PDF](figures/objectives.pdf) · [Losses by preference](figures/loss-bands.png) · [Loss bands PDF](figures/loss-bands.pdf)

Both losses are minimized. On the image tasks, $L_1$ and $L_2$ are the test cross-entropies for the bottom-right and top-left labels. Each curve connects **20 measured means in preference order**. Shading shows one sample standard deviation across seeds 0–5. The [protocol](reproduction.md#reading-the-figures) explains the two-dimensional bands.

| Task | Method | Weighted cross-entropy ↓ | Nondominated points ↑ |
| :-- | :-- | --: | --: |
| MultiMNIST | HyperNet | 0.23545 ± 0.00560 | 17.67 ± 1.03 |
| MultiMNIST | LORPMAN | 0.23773 ± 0.00260 | 18.00 ± 0.89 |
| Multi-Fashion-MNIST | HyperNet | 0.45129 ± 0.00530 | 19.00 ± 0.89 |
| Multi-Fashion-MNIST | LORPMAN | 0.46344 ± 0.00715 | 19.00 ± 0.89 |

For each seed, we average $wL_1+(1-w)L_2$ over the 20 preferences and count the nondominated points out of 20. The table shows the mean ± sample standard deviation across seeds. HyperNet has the lower mean weighted loss on both tasks. On Multi-Fashion-MNIST both methods average 19 nondominated points.

### Preference mapping

![Each panel links 20 scaled input preferences to both models’ mean loss pairs. The VLMOP1 curves nearly overlap along the analytical front.](figures/mapping.png)

[Full size](figures/mapping.png) · [Vector PDF](figures/mapping.pdf) · [720 measured pairs](data/mapping.csv)

The grey line shows $0.4(w,1-w)$ for display. Thin lines link each input to its corresponding loss pair for each method. The insets enlarge the image results. On VLMOP1 the two methods nearly coincide with the dashed analytical Pareto front.

### Six-seed hypervolume

| Task | HyperNet | LORPMAN |
| :-- | --: | --: |
| MultiMNIST | **0.85471 ± 0.00395** | 0.85118 ± 0.00247 |
| Multi-Fashion-MNIST | **0.69989 ± 0.00463** | 0.69080 ± 0.00451 |
| VLMOP1 | **0.79653 ± 0.00002** | 0.79637 ± 0.00010 |

Higher hypervolume (HV) is better. We compute one HV per seed at **11 preferences including both endpoints**, then report the mean ± sample standard deviation. Image HV uses test accuracies relative to $(0,0)$. VLMOP1 HV uses losses relative to $(1,1)$. Bold marks the larger mean within each row.

[Per-seed HV and model sizes](data/by-seed.csv) · [396 evaluation pairs](data/points.csv) · [HV summary](data/summary.csv)

### Training progress

![Six-seed training cross-entropy over 20 or 22 epochs for the paired image tasks.](figures/convergence.png)

[Vector PDF](figures/convergence.pdf) · [Per-epoch measurements](data/training.csv)

After each epoch, we evaluated five fixed preferences on the same 4,096 unaugmented training pairs. HyperNet trained for 22 epochs on MultiMNIST and 20 on Multi-Fashion-MNIST. LORPMAN trained for 22 epochs on both. All reported test results use the final models.

### Reproduce the comparison

Run `python -m scripts.psl_comparison.report` from the repository root. It reads the [CSV files](data/) and writes the plots, both tables and an offline preference slider to `build/psl-comparison/`.

[Fixed settings and training commands](reproduction.md) · [Code](../../scripts/psl_comparison/) · [Regression tests](../../tests/test_psl_comparison.py)

## VLMOP2

Each network maps a preference vector to a ten-dimensional decision. We evaluated each trained network at 20 preferences, varying the first weight from 0.01 to 0.99. Both objectives are minimized.

### Predicted solutions

Each line connects a preference (blue, scaled by 0.4 for display) to its predicted objective pair (orange). The red curve shows the true Pareto front. All six panels use seed 0.

![Six methods on VLMOP2. EPO and PMGDA follow the front, while Agg-LS concentrates predictions at its endpoints.](../../docs/figures/vlmop2/psl-solutions.png)

### Five-seed results

EPO and PMGDA both reached a mean hypervolume of **0.319**. Agg-LS reached both ends of the front but left the middle empty. Its mean span was 0.981 and its mean hypervolume was only 0.044.

![Nine metrics for six methods. Mean preference angle was 0.336 degrees for EPO and 0.343 degrees for PMGDA.](../../docs/figures/vlmop2/psl-metrics.png)

The table reports the mean and population standard deviation across seeds 0–4. The HV reference point is (1, 1). Spacing and Sparsity are multiplied by 100. See the [metric formulas](../../README.md#metric-formulas).

### Reproduction

We trained each model for 3,000 Adam steps with a batch size of 128 and a learning rate of 0.001.

[Reproduction guide](../../academic/vlmop2-psl.md) · [Training and evaluation](../../scripts/vlmop2_psl/) · [Regression tests](../../tests/test_vlmop2_psl.py) · [Method formulas](../../academic/psl.md) · [PSL theory](../../academic/psl-theory.md)
