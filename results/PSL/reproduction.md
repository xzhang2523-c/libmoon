# Reproducing HyperNet and LORPMAN

[PSL report](README.md#hypernet-vs-lorpman) · [Training code](../../scripts/psl_comparison/train.py) · [Tests](../../tests/test_psl_comparison.py)

## Rebuild the report without training

Use Python 3.11 or 3.12 from the repository root. A CPU suffices for the report. All input records are under [data](data/).

~~~bash
python -m pip install torch==2.6.0 numpy==1.26.4 scipy==1.14.1 matplotlib==3.11.2
python -m scripts.psl_comparison.report --output build/psl-comparison
~~~

Open `build/psl-comparison/explore.html` in a browser to select a preference and inspect all six seeds offline. The same folder contains PNG and PDF figures and `table.md`. The [report script](../../scripts/psl_comparison/report.py) checks the input grids and recomputes each seed’s HV before checking the summary.

Run the tests in a LibMOON+ environment with pytest installed.

~~~bash
python -m pytest -q tests/test_psl_comparison.py
~~~

## Reading the figures

- **Preference curves.** Each of 36 final models predicts 20 points for evenly spaced $w$ from 0.01 through 0.99. Each preference is $\alpha=(w,1-w)$. The figure joins the mean loss pairs in that order. There is no interpolation of missing measurements, smoothing or removal of dominated points.
- **Uncertainty.** For each task, method and input, the six loss pairs give a sample covariance matrix with denominator 5. Each ellipse has a projected radius of one sample standard deviation in every direction. The plotted band joins consecutive ellipses by their convex hull. [Separate loss curves](figures/loss-bands.png) show the marginal means ± one sample standard deviation. These bands describe variability across training seeds.
- **Image metrics.** For each seed the weighted cross-entropy is the mean of $w L_1+(1-w)L_2$ over the 20 inputs. A point is dominated if another point from the same seed has both losses no larger and at least one strictly smaller. Both metrics are summarized across seeds with the sample standard deviation.
- **Hypervolume.** The [HV grid](data/points.csv) uses $w=0,0.1,\ldots,1$. For image tasks, take the union of rectangles from the origin to the two test accuracies. For VLMOP1, take the union of rectangles between the loss pairs and $(1,1)$, excluding points above the reference in either dimension. Compute this area for each seed separately before averaging.

## Retrain the models

Use the [two ParetoMTL files](../mtl/CPU_BASELINES.md#reproduce-the-experiments) listed below. Obtain them from a trusted source. [The loader](../../scripts/psl_comparison/train.py) checks their SHA-256 digests before reading the pickle files.

| File | SHA-256 |
| --- | --- |
| multi_mnist.pickle | e71706ce952fe293d50ff1fc82a50ee3376b462490656290758f7bf4c14e48f9 |
| multi_fashion.pickle | 68ffd87d0c7896f45a4eddb05cea0b55e476f18f0f428dd3542a3b22914b47b3 |

Pass the directory containing both files as `--data`. The command creates a fresh output folder, trains all 36 models, verifies their records and rebuilds the report. Set `--gpus` to the number of available GPUs from 1 to 8, or use 0 for CPU training. To run the synthetic task alone, use the second command with its own output folder.

~~~bash
python -m scripts.psl_comparison.reproduce --data data --gpus 2 --output build/psl-training
python -m scripts.psl_comparison.reproduce --vlmop1-only --output build/psl-synthetic
~~~

The [runner](../../scripts/psl_comparison/reproduce.py) saves one checkpoint and one JSON record per task, method and seed in `runs/`. The full run also produces `data/` and `figures/`. The published CSV records contain the final seeds 0–5. The fixed recipes below reproduce those runs without performing a new search. Image training used PyTorch 2.6.0 on CUDA. VLMOP1 used PyTorch 2.7.0 on CPU. Floating-point results may change slightly across software versions and devices.

## Image tasks

Each model trains on 120,000 pairs in batches of 256. The loader rescales pixels, resizes each 36 × 36 image to 28 × 28 and assigns the bottom-right label to the first head. The test set has 20,000 pairs. Each seed controls model initialization. Separate generators control minibatch order, preference sampling and one-pixel shifts. The two methods use the same LeNet architecture with two classification heads.

| Task | Method | Epochs | Peak Adam rate | Order coefficient | Margin | Peak shift probability |
| :-- | :-- | --: | --: | --: | --: | --: |
| MultiMNIST | HyperNet | 22 | 0.001 | 0.60 | 0.020 | 0.70 |
| Multi-Fashion-MNIST | HyperNet | 20 | 0.0008 | 0.25 | 0.015 | 0.55 |
| Both | LORPMAN | 22 | 0.003 | 1.65 | 0.030 | 0.70 |

The first 4% of updates warm up the learning rate from 15% of its peak. Cosine decay then reduces it to 1.2% of its peak. Each batch uses four preferences, drawing one first weight from each of $[0,0.1625]$, $[0.25,0.5]$, $[0.5,0.75]$ and $[0.8375,1]$. All four evaluations share the same augmented images. The shift probability falls to 20% of its peak over the last fifth of training.

Both methods sum the four weighted losses and add a preference ordering term inspired by [Chen and Kwok, Appendix C](https://arxiv.org/pdf/2407.20734). For each objective, the code takes all six pairs of preferences. It penalizes a higher weight whose corresponding loss fails to decrease by the configured margin times the weight difference. The [implementation](../../scripts/psl_comparison/train.py) applies a log-mean-exp to the positive violations.

HyperNet uses three hidden layers of width 100 and generates all parameters. LORPMAN uses a shared matrix and two low-rank updates in each layer,

$$
W_\ell(\alpha)=W_{\ell,0}+s\sum_{i=1}^{2}\alpha_i B_{\ell,i} A_{\ell,i}.
$$

For both image tasks the rank is 8, the scale is 4 and the orthogonality coefficient is 0.005. The factor learning rate peaks at 0.0024. Shared weights and biases freeze after epoch 20. These are tuned variants of the two methods.

## VLMOP1

The ten-dimensional decision is represented as a 2 × 5 matrix with entries clipped to $[-1,1]$. Both models train for 3,000 Adam updates at an initial rate of 0.001 with cosine decay to 0.00008. Each step draws one preference from each equal quarter of the unit interval. The objective is the sum of the four weighted losses. LORPMAN uses rank 1 and scale 2, freezes its shared matrix after step 2,400 and disables the orthogonality penalty.

For weight $w$ on $L_1$, the optimal decision has every coordinate equal to $(2w-1)/\sqrt{10}$. The corresponding pair $((1-w)^2,w^2)$ traces the analytical front.
