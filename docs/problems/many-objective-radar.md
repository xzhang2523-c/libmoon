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

- **Coverage** divides the union area by the area at 100% accuracy on every spoke. The spread is the population standard deviation in percentage points over seeds 0–4.
- **Coverage gained** subtracts the largest individual polygon area from the union area, in percentage points (pp). We take the difference before rounding each seed.
- **Mean best accuracy** takes the highest accuracy across the five models for each client and then averages across clients. It describes an oracle that knows the held-out scores. A deployed system would need a model selection rule using separate data.

| Seed | MosT coverage | STCH-Set coverage | MosT gain (pp) | STCH-Set gain (pp) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 64.09% | 64.75% | 6.78 | 0.00 |
| 1 | 57.80% | 60.13% | 8.56 | 0.49 |
| 2 | 62.22% | 67.67% | 5.73 | 0.00 |
| 3 | 64.25% | 62.90% | 7.34 | 0.00 |
| 4 | 59.62% | 59.23% | 4.81 | 0.01 |

## What the methods optimize

This LibMOON experiment treats each client as one minimization objective. Its loss averages cross-entropy for the left and right digits. We simulate the clients in one process with access to their minibatches. The [DREAM example](federated.md#radar-coverage) instead uses two task objectives and local federated updates. Its communication rounds have a different meaning from the Adam steps here.

Both methods start with the same five independently initialized networks per seed and see exactly the same client minibatches. Each step samples 16 training images per client with replacement. Each method takes 150 Adam steps at a learning rate of 0.003. The final models are evaluated once. The budget matches updates and examples, while the computational costs differ.

- [MosT](../../libmoon/solver/gradient/methods/most_solver.py) solves balanced optimal transport on the 100 × 5 loss matrix. Each model receives 20 clients. Only gradients with positive transport mass enter its minimum-norm update. There are no auxiliary objectives.
- [STCH-Set](../../libmoon/solver/gradient/methods/stch_set.py) minimizes the smooth maximum over clients of the smooth minimum across models, using a temperature of 0.1 for both operations.

The digit pairing and client partition use seed 0 and Dirichlet concentration 0.2. Each client reserves the last fifth of its shuffled shard, rounded down with a minimum of one image. In total, 48,045 training images and 11,955 held-out images come from the MNIST training split. Each radius is the mean of the two held-out digit accuracies for a single model and client. Both charts use the same client order and scale.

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
