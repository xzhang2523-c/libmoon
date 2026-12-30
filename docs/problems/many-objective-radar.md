# MosT vs. STCH-Set on 100 clients

[Methods](../../README.md#supported-solvers-and-problems) · [Multi-MNIST](federated.md#multi-mnist) · [Radar coverage](federated.md#radar-coverage) · [Client scores](../../results/many-objective/radar/) · [Training](../../examples/many_objective_radar.py) · [Plot](../../examples/plot_many_objective_radar.py)

![Two Multi-MNIST radars. Seed 0 coverage is 64.09% for MosT and 64.75% for STCH-Set.](../figures/many-objective-radar.png)

**Why do similar areas look so different?** Each spoke is one client. The colored rim shows which of the five models scored highest on that client, breaking ties by model index. In seed 0, all five MosT models win somewhere. STCH-Set model 5 wins on all 100 clients. The black outline encloses the union of the five polygons. Overlaps count once.

## Results across five paired seeds

| Method | Best single-model coverage | Five-model coverage ↑ | Coverage gained | Mean best accuracy per client ↑ |
| --- | ---: | ---: | ---: | ---: |
| [MosT](../../academic/finite.md#most) | 54.95% | 61.60% ± 2.53 | **6.64 pp** | **80.25%** |
| [STCH-Set](../../academic/finite.md#stch-set) | **62.83%** | **62.94% ± 3.08** | 0.10 pp | 79.41% |

STCH-Set had higher coverage in three of the five runs. MosT gained more area from combining models. These are paired observations on one fixed split. The ranking depends on which measure you use.

Values are means over seeds 0–4. The ± term is the population standard deviation of five-model coverage in percentage points. See [radar metrics](#radar-metrics) for the formulas.

| Seed | MosT coverage | STCH-Set coverage | MosT gain (pp) | STCH-Set gain (pp) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 64.09% | 64.75% | 6.78 | 0.00 |
| 1 | 57.80% | 60.13% | 8.56 | 0.49 |
| 2 | 62.22% | 67.67% | 5.73 | 0.00 |
| 3 | 64.25% | 62.90% | 7.34 | 0.00 |
| 4 | 59.62% | 59.23% | 4.81 | 0.01 |

## Radar metrics

For model $i$ and client $j$, the radius is the mean of the two held-out digit accuracies, each in $[0,1]$. Connect the $n=100$ equally spaced spokes in client ID order to form polygon $P_i$.

$$
r_{ij}=\frac{a_{ij}^{L}+a_{ij}^{R}}{2},\qquad r_{i,n+1}=r_{i,1}.
$$

**Coverage** measures area relative to a perfect score on every spoke. Let $A$ denote area and $A_\star=\frac{n}{2}\sin(2\pi/n)$ the area of the unit polygon. For one model and for all five together,

$$
C_i=\frac{A(P_i)}{A_\star}=\frac{1}{n}\sum_{j=1}^{n}r_{ij}r_{i,j+1},
\qquad C=\frac{A\left(\bigcup_{i=1}^{5}P_i\right)}{A_\star}.
$$

The [area calculation](../../libmoon/metrics/radar.py) follows edge crossings between spokes. Connecting the highest scores directly can overstate coverage when adjacent clients prefer different models.

**Coverage gained** is the extra area beyond the best single model, in percentage points. We compute it per seed before rounding.

$$
C_{\mathrm{best}}=\max_i C_i,\qquad
\Delta_{\mathrm{pp}}=100\left(C-C_{\mathrm{best}}\right).
$$

**Mean best accuracy** lets each client choose its best model using held-out scores. This is an oracle estimate. Deployment requires separate data for model selection.

$$
\bar{a}_{\mathrm{best}}=\frac{1}{n}\sum_{j=1}^{n}\max_i r_{ij}.
$$

## What the methods optimize

This LibMOON experiment treats each client as one minimization objective. Its loss averages cross-entropy for the left and right digits. We simulate the clients in one process with access to their minibatches. The [DREAM example](federated.md#radar-coverage) instead uses two task objectives and local federated updates. Its communication rounds have a different meaning from the Adam steps here.

Both methods start with the same five independently initialized networks per seed and see exactly the same client minibatches. Each step samples 16 training images per client with replacement. Each method takes 150 Adam steps at a learning rate of 0.003. The final models are evaluated once. The budget matches updates and examples, while the computational costs differ.

- [MosT](../../libmoon/solver/gradient/methods/most_solver.py) solves balanced optimal transport on the 100 × 5 loss matrix. Each model receives 20 clients. Only gradients with positive transport mass enter its minimum-norm update. There are no auxiliary objectives.
- [STCH-Set](../../libmoon/solver/gradient/methods/stch_set.py) minimizes the smooth maximum over clients of the smooth minimum across models, using a temperature of 0.1 for both operations.

The digit pairing and client partition use seed 0 and Dirichlet concentration 0.2. Each client reserves the last fifth of its shuffled shard, rounded down with a minimum of one image. In total, 48,045 training images and 11,955 held-out images come from the MNIST training split. Both charts use the same client order and scale.

## Reproduce the comparison

The [saved runs](../../results/many-objective/radar/) contain each model's two accuracies per simulated client. Redraw any seed directly from a checkout with LibMOON installed.

```bash
python examples/plot_many_objective_radar.py --seed 0 --out comparison.png
```

To train from scratch, use a fresh output directory. The preparation command downloads MNIST. The remaining commands run offline. For a single pair, pass `--seed 0` to the training command.

```bash
python examples/prepare_federated.py --problem FMOL-MULTIMNIST --data-root ../fmol-data
python examples/many_objective_radar.py --data-root ../fmol-data --out ../paired-runs
python examples/plot_many_objective_radar.py --directory ../paired-runs --seed 0 --out comparison.png
```

The archived runs used CPU execution with PyTorch 2.7.0 and NumPy 2.2.6. These versions are outside the package's pinned test range. Use the supported dependencies for a new installation and expect some numerical variation.
