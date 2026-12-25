# Multi-task learning

[All results](../) · [Adult](#adult) · [Credit](#credit) · [COMPAS](#compas) · [MultiMNIST](#multimnist) · [Multi-Fashion-MNIST](#multi-fashion-mnist) · [Reproduction](#reproduction)

## Adult

Panel (a) shows [PMGDA](../../academic/finite.md#pmgda) on each dataset. Each blue dot shows one model's final test losses $(L_1,L_2)$. Both losses are minimized. Each panel contains ten points, including overlaps. Dashed lines show ten preference directions for reference. Axis limits vary by panel.

![Adult test losses L1 and L2 for PMGDA and nine baselines](losses/adult.png)

[Full size](losses/adult.png) · [100 loss pairs and preference rays](losses/adult.json) · 9,769 test examples

**PMGDA** · h_tol = 0.01 · σ = 0.5 · validation HV 0.67182 (default 0.66533)

Agg-LS concentrates in a narrow range of $L_1$ (0.3146–0.3167). The two largest MOO-SVGD losses (7.84 and 11.43) explain the wider horizontal scale in panel (i).

### Fairness classification

For Adult, Credit and COMPAS, $L_1$ is binary cross-entropy and $L_2$ is the relaxed difference of equality of opportunity (DEO). Let $p_i$ be the sigmoid probability, $y_i$ the binary label and $a_i$ the recorded sex group. Both denominators use the **entire test set** of size $N$.

$$
L_1=-\frac{1}{N}\sum_{i=1}^N \left[y_i\log p_i+(1-y_i)\log(1-p_i)\right]
$$

$$
L_2=\frac{1}{N}\left|\sum_{i:a_i=0,\,y_i=1}\tanh(p_i)-\sum_{i:a_i=1,\,y_i=1}\tanh(p_i)\right|
$$

[LibMOON §4.3](https://arxiv.org/pdf/2409.02969#page=8) cites the signed difference in [Ruchte & Grabocka, Eq. 6](https://arxiv.org/pdf/2103.13392#page=5). The [LibMOON implementation](../../libmoon/problem/mtl/objectives.py) takes the absolute value and uses $c=1$ on sigmoid probabilities. Only positive labels contribute to the sums. We take the absolute value once after combining all test batches.

## Credit

![Credit test losses L1 and L2 for PMGDA and nine baselines](losses/credit.png)

[Full size](losses/credit.png) · [100 loss pairs and preference rays](losses/credit.json) · 6,000 test examples

**PMGDA** · h_tol = 0.01 · σ = 0.5 · validation HV 0.58133 (default 0.56847)

## COMPAS

![COMPAS test losses L1 and L2 for PMGDA and nine baselines](losses/compas.png)

[Full size](losses/compas.png) · [100 loss pairs and preference rays](losses/compas.json) · 1,235 test examples

**PMGDA** · h_tol = 0.003 · σ = 0.95 · validation HV 0.34993 (default 0.34953)

## Paired image classification

[LibMOON Table 2](https://arxiv.org/pdf/2409.02969#page=4) assigns the bottom-right object to $L_1$ and the upper-left object to $L_2$. Each term uses the probability that its head assigns to the correct class. The [loader](../../libmoon/problem/mtl/loaders/multimnist_loader.py) stores the upper-left label first.

$$
L_1=-\frac{1}{N}\sum_{i=1}^N \log p_{i,\mathrm{BR}}(y_{i,\mathrm{BR}}),\qquad
L_2=-\frac{1}{N}\sum_{i=1}^N \log p_{i,\mathrm{UL}}(y_{i,\mathrm{UL}})
$$

### MultiMNIST

![MultiMNIST test losses L1 and L2 for PMGDA and nine baselines](losses/mnist.png)

[Full size](losses/mnist.png) · [100 loss pairs and preference rays](losses/mnist.json) · 20,000 test examples

**PMGDA** · h_tol = 0.01 · σ = 0.5 · validation HV 6.07420 (default 4.84816)

### Multi-Fashion-MNIST

![Multi-Fashion-MNIST test losses L1 and L2 for PMGDA and nine baselines](losses/fashion.png)

[Full size](losses/fashion.png) · [100 loss pairs and preference rays](losses/fashion.json) · 20,000 test examples

**PMGDA** · h_tol = 0.003 · σ = 0.5 · validation HV 4.72798 (default 3.77856)

## Reproduction

We use the layout of [LibMOON Figure 5](https://arxiv.org/pdf/2409.02969#page=9). We trained PMGDA on all five datasets and retained the nine baseline panels from the previous runs. These are single-seed measurements. The Adult training split gives 87 input features and 27,905 parameters, compared with 28,033 parameters in the paper.

- Each solver uses ten networks, seed 0, the same initial weights by network index and the same batch order on each dataset. Adam uses a learning rate of 0.001.
- Tabular tasks use M1 for 10 epochs with batches of 256. Image tasks use MultiLeNet (`pmtl_2019`) for 3 epochs with batches of 512.
- We use [LibMOON's angular preference grid](../../libmoon/util/mtl.py). HVGrad, MGDA-UB and MOO-SVGD use the rays only as visual guides. HVGrad uses reference points (1, 1) for tabular tasks and (3, 3) for images. PMTL spends the first fifth of updates on sector constraints.
- The server ran Python 3.11.4, PyTorch 2.9.1+cu129, NumPy 1.26.4, pandas 2.3.3 and scikit-learn 1.6.1. Hardware and library versions can affect the results.

### PMGDA tuning

The [batched solver](../../scripts/mtl_results/loss_directions.py) uses the shared gradients to compute PMGDA weights, then applies them to the full model. The tolerance `h_tol` controls when to switch from correction to prediction. The correction step uses σ to set the minimum progress toward the preference ray.

We tested `h_tol` in {0.01, 0.003} and σ in {0.95, 0.5}, starting with the [defaults](../../libmoon/config/pmgda.json) of 0.01 and 0.95. For each dataset we maximized validation hypervolume (HV) with the same reference point as HVGrad. A tie keeps the earlier candidate. The linked JSON files contain all four trials and their validation losses.

The tabular tasks use the existing 10% validation split. For images, we held out 12,000 of the 120,000 training pairs with split seed 42. After selection we retrained from scratch on the original training split, including all 120,000 pairs for images, and evaluated the final models on the test split. Only PMGDA received these extra tuning runs.

### Commands

To redraw the figures from the committed coordinates and verify the report, run these commands from the repository root.

```bash
python -m scripts.mtl_results.figures
python -I scripts/verify_results.py
```

To retrain, follow the [data and split instructions](CPU_BASELINES.md#reproduce-the-experiments) and use a fresh output directory. Add `--tasks adult` to both commands to run just the first figure. With a matching runtime and protocol, add `--reuse-baselines results/mtl/losses` to the training command to rerun only PMGDA.

```bash
python -m scripts.mtl_results.loss_train --data DATA --output new-losses --device cuda
python -m scripts.mtl_results.figures --input new-losses
```

[Objective code](../../scripts/mtl_results/loss_train.py) · [Solver directions](../../scripts/mtl_results/loss_directions.py) · [Tests](../../tests/test_mtl_results.py)
