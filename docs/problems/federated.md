# Federated multi-objective learning

[Problems](../../README.md#problems) · [DREAM paper](https://proceedings.mlr.press/v306/zhou26ak.html) · [Multi-MNIST results](#multi-mnist-results) · [Radar coverage](#radar-coverage) · [MosT vs. STCH-Set](many-objective-radar.md) · [Runner](../../examples/federated.py) · [Solver](../../libmoon/solver/federated.py)

Train a single shared encoder with one classification head per task. For each task $j$, minimize $F_j(w)=K^{-1}\sum_{k=1}^K \ell_{kj}(w)$, where $\ell_{kj}$ is client $k$'s mean cross-entropy for that task. All $K$ clients have equal weight regardless of training set size. Evaluate the final model on the held-out examples, reporting the loss and accuracy of every task separately.

These benchmarks follow Yuan Zhou, Yidan Ou and Xinli Shi, [DREAM](https://proceedings.mlr.press/v306/zhou26ak.html), ICML 2026, Algorithm 1, Section 5 and Appendix H. LibMOON implements the paper independently. The [ICML poster](https://icml.cc/virtual/2026/poster/65170) and paper provided the specification. We could not verify an author-maintained code release.

| Problem | Task labels in output order | Clients | Split | Local steps |
| --- | --- | ---: | --- | ---: |
| [`FMOL-MULTIMNIST`](#multi-mnist) | Left digit, right digit | 10 | Dirichlet | 40 |
| [`FMOL-2MNIST-FMNIST`](#mixed-digits-and-fashion) | First digit, second digit, clothing | 50 | Dirichlet | 50 |
| [`FMOL-CIFAR100`](#cifar-100) | Fine class, coarse class | 10 | IID | 20 |
| [`FMOL-CELEBA`](#celeba) | 40 binary attributes | 10 | Dirichlet | 20 |

## Run the benchmark

Use the source checkout for this preview. The commands below download the public digit data once and run three communication rounds on CPU. Choose an external data directory. Only the preparation command accesses the network.

```bash
python -m pip install -e .
python examples/prepare_federated.py --problem FMOL-MULTIMNIST --data-root ../fmol-data
python examples/federated.py --problem FMOL-MULTIMNIST --data-root ../fmol-data --method exact --rounds 3 --out run.json
```

Use `--method step` or `--method fedavg` with a fresh output path for a comparison. Change the problem in both commands for the mixed digits or CIFAR-100 tasks. Supply CelebA separately. Every JSON file includes client sizes, settings, package versions, initial metrics and each round's weights, losses and accuracies.

## Multi-MNIST results

![Per-task test loss trajectories and mean accuracy over 100 rounds](../figures/fmol-multimnist.png)

| Method | Left loss | Right loss | Left accuracy | Right accuracy | Mean accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| [DREAM Exact](../../results/federated/FMOL-MULTIMNIST-0-exact.json) | 0.9943 | 1.0161 | 65.73% | 68.63% | 67.18% |
| [DREAM Step](../../results/federated/FMOL-MULTIMNIST-0-step.json) | 1.0456 | 1.0586 | 64.24% | 66.19% | 65.22% |
| [FedAvg](../../results/federated/FMOL-MULTIMNIST-0-fedavg.json) | 0.3085 | 0.2539 | 89.95% | 92.10% | 91.03% |

FedAvg obtained the lowest test loss on both tasks in this run. The methods use the same server multiplier, but DREAM normalizes each client difference by the product of the local learning rate and local step count. FedAvg applies the full averaged difference. A broader comparison would tune the server rate on validation data and repeat across seeds.

These are **single-seed CPU runs** with 60,000 training and 10,000 test examples. Each method starts with the same model and client split. The table reports round 100. Lower cross-entropy and higher accuracy are better. The left panel follows the training trajectory, so a point can be dominated by an earlier point. The right panel averages both task accuracies. The comparison holds communication rounds fixed. DREAM performs a separate local optimization per task while FedAvg uses a joint loss.

The recorded CPU runs used PyTorch 2.7.0, NumPy 2.2.6 and SciPy 1.15.3. These versions exceed the current installation bounds. Use the supported dependency versions for a fresh install and expect some variation in the trajectories.

To repeat the plot, run the three methods with `--seed 0 --rounds 100` and write their JSON files to an empty directory using the names in [the archive](../../results/federated/). Then run `python examples/plot_federated.py --directory PATH`. Run the plotter without arguments to render the stored histories directly. Appendix H reports averages over five seeds. These runs test the LibMOON implementation and do not reproduce the paper's aggregate scores.

## Radar coverage

![Five DREAM Step models on the same 100 Multi-MNIST clients](../figures/fmol-multi-radar.png)

**How to read the example.** Client 1 is at the top. On its 174 held-out images, S1 recognized 68.39% of the left digits and 46.55% of the right digits. Their mean gives the blue radius of 57.47%. S5 scored 52.87% and 61.49%, for a similar mean of 57.18%. Use the per-task views to see these differences.

S5 had the highest mean accuracy across clients (60.77%). It covered 36.82% of the full radar on its own. Adding the other four models increased coverage to **36.88%**, a gain of just 0.06 percentage points. The colored rim marks the first winner on each client. The table credits every model tied for first.

### Definition

Radar coverage is a LibMOON metric for a set of federated models. We use it alongside the task losses and accuracies reported for DREAM. For model $s$, average its task accuracies on each client and connect those radii in client ID order to obtain a polygon $P_s$. Write $A(P)$ for area. With $C$ equally spaced spokes, the all-perfect polygon has area $A_\star=\frac{C}{2}\sin(2\pi/C)$.

$$
\mathrm{RadarCoverage}=\frac{A\left(\bigcup_{s=1}^{S} P_s\right)}{A_\star}\in[0,1].
$$

The [implementation](../../libmoon/metrics/radar.py) finds crossings between straight polygon edges on each pair of adjacent spokes. The black outline traces their union, so overlapping regions count once. Joining the best radii across clients can overstate this area when different models win on adjacent spokes. A uniform accuracy of 50% covers 25% of the reference polygon.

Higher coverage means more of the reference area is covered. A single strong model can achieve high coverage. Keep the client IDs and order, data split, task aggregation, training budget and number of models fixed for comparisons. Adding models can only increase or preserve the union. Rearranging clients changes adjacency and can change the score.

### Recorded client profiles

These are separate, single-seed **100-client simulations**. Each model starts from the same initialization and partition within a problem. We reserve the last fifth of each shuffled client shard (rounded down, at least one row) for evaluation before training. No official test images are used in the radars. All clients participate in every round with two local steps per task and batch size 16. Each spoke weights tasks equally, and each mean weights clients equally.

| Problem | Split | Rounds | Server learning rate | Held-out images | Best single-model area | Five-model coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Multi-MNIST | Dirichlet, $\alpha=0.2$ | 150 | 1.0 | 11,955 | 36.82% | **36.88%** |
| 2MNIST + FMNIST | Dirichlet, $\alpha=0.2$ | 50 | 1.0 | 11,955 | 8.34% | **8.36%** |
| CIFAR-100 | IID | 20 | 1.0 | 10,000 | 0.23% | **0.28%** |

<details>
<summary>2MNIST + FMNIST · Two digits and one clothing label</summary>

![Client accuracy on two digits and one clothing label](../figures/fmol-mixed-radar.png)

All five models completed 50 rounds with a server learning rate of 1.0. In separate 150-round trials, S4 diverged at rate 1.0 and S1 diverged at 0.35. The chart uses only the complete 50-round experiment.

</details>

<details>
<summary>CIFAR-100 · Fine and coarse labels</summary>

![CIFAR-100 short run on 100 clients with a magnified radial scale](../figures/fmol-cifar-radar.png)

This 20-round run checks the evaluation pipeline. Mean accuracy across the two tasks is only 2.76–4.74%. The plot magnifies 0–15% for readability. Coverage still uses the full 100% reference.

</details>

### Reproduce the example

The [recorded profiles](../../results/federated/profiles/) contain per-client, per-task accuracies and holdout counts. Run this from the checkout to compute the metric without downloading images or training.

```python
import json
from pathlib import Path
import numpy as np
from libmoon.metrics import compute_radar_coverage

root = Path("results/federated/profiles")
files = sorted(root.glob("FMOL-MULTIMNIST-s*.json"))
scores = np.array([json.loads(f.read_text())["accuracy"] for f in files])
print(scores.shape)  # (5 models, 100 clients, 2 tasks)
print(f"{compute_radar_coverage(scores.mean(axis=2)):.2%}")  # 36.88%
```

Use the [plotter](../../examples/plot_federated_profiles.py) to show all tasks or select one by its one-based index. The optional `--order winner` groups clients for exploration and labels the result as reordered.

```bash
python examples/plot_federated_profiles.py --out multi.png
python examples/plot_federated_profiles.py --task 1 --out left-digit.png
python examples/plot_federated_profiles.py --problem FMOL-2MNIST-FMNIST --out mixed.png
python examples/plot_federated_profiles.py --problem FMOL-CIFAR100 --radius-limit 0.15 --out cifar.png
```

To retrain, prepare the dataset as above, then use a fresh output directory. The [profile runner](../../examples/federated_profiles.py) trains five models. Each preference $p$ sets the DREAM correction matrix to $\mathrm{diag}(m p)$ for $m$ tasks. DREAM updates its simplex weights during training. The plotted preferences are the inputs to the correction matrix.

```bash
python examples/federated_profiles.py --problem FMOL-MULTIMNIST --data-root ../fmol-data --out ../profiles --clients 100 --rounds 150 --local-steps 2 --seed 0
python examples/plot_federated_profiles.py --directory ../profiles --out multi-rerun.png
```

For the mixed dataset use `--problem FMOL-2MNIST-FMNIST --rounds 50`. For CIFAR-100 use `--problem FMOL-CIFAR100 --rounds 20`. The same scripts support [CelebA](#celeba) with user-supplied data and five groups of eight attributes. Start with `--clients 10 --alpha 1` and ensure each client has at least two images. No real CelebA profiles are included.

## Use another solver

```python
from libmoon.util import get_problem
from libmoon.solver.federated import FederatedTrainer

p = get_problem("FMOL-MULTIMNIST", seed=0)
train = p.load_data("../fmol-data", "train")
clients = p.partition(train.targets)
model = p.build_model()
x, y = train[int(clients[0][0])]
losses = p.losses(model, x[None], y[None])  # Differentiable vector, one entry per task

trainer = FederatedTrainer(p, train, model=model, method="exact")
weights = trainer.step()
print(weights, p.evaluate(trainer.model, p.load_data("../fmol-data", "test")))
```

Use `p.losses` on batches from each client to implement a different aggregation rule. A compatible model returns a list of logits in task order. Each input batch has shape `[batch, channels, height, width]` and the target matrix has shape `[batch, tasks]`. The federation is simulated in one CPU process with full participation. It provides no network isolation or privacy guarantee.

## Data and partitioning

Training and test images are paired independently. Pixels scale to [0, 1]. All tasks are present at each client. The default Dirichlet concentration is 0.2. LibMOON draws a client probability vector for each class of the first task, allocates that class's rows by a multinomial draw and fills empty clients by moving one row from the largest shard. IID mode shuffles all rows and splits them evenly. Each training example belongs to one client. These conventions, the exact layer widths, pairing offsets, sampling with replacement and the server learning rate are implementation choices. Override the split with `get_problem(name, clients=10, partition="iid", seed=7)`.

### Multi-MNIST

Each [MNIST](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py) digit is resized to 20 × 20. Place the first in the upper left and the second in the lower right of a 28 × 28 canvas. Take the pixelwise maximum. The two heads each predict one of ten digits. We use a shared two-convolution LeNet-style encoder and a 64-unit hidden layer.

### Mixed digits and fashion

Stack two paired MNIST views and one [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) image as three input channels. Each head predicts one of ten classes. Appendix H.3 uses 300 rounds. Run `--rounds 300` to select that budget. The CLI uses fixed weights (0.1, 0.3, 0.6) for the FedAvg comparison on this problem.

The three-round CPU smoke runs used all 50 clients and all 10,000 test examples. Task accuracies stayed close to chance at this short budget. The records for [Exact](../../results/federated/FMOL-2MNIST-FMNIST-0-exact.json), [Step](../../results/federated/FMOL-2MNIST-FMNIST-0-step.json) and [FedAvg](../../results/federated/FMOL-2MNIST-FMNIST-0-fedavg.json) verify the data and training path.

### CIFAR-100

Use the [binary distribution](https://www.cs.toronto.edu/~kriz/cifar.html) with files `cifar-100-binary/train.bin` and `test.bin`. The loader reads the original fine and coarse labels for every image. One VGG-style encoder with GroupNorm feeds a 100-class head and a 20-class head. This differs from the library's twenty separate five-class CIFAR tasks.

### CelebA

Obtain [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) directly under its terms. Place `img_align_celeba/`, `list_attr_celeba.txt` and `list_eval_partition.txt` under `DATA_ROOT/celeba/`. The loader uses partition 0 for training and 2 for testing. It preserves attribute order, maps −1 and +1 to 0 and 1, and resizes aligned RGB images to 64 × 64. A three-convolution encoder feeds forty two-class heads. Automated tests use generated fixtures without real face images.

## Solver settings

The default batch size is 16, the local learning rate is 0.05 and the server learning rate is 1. DREAM starts with zero control variates, zero previous task updates and uniform simplex weights. It uses momentum γ = 0.5, regularization ρ = 0.1 and identity task correction. Each client trains a separate copy of the global parameters per task. The server averages normalized task updates across clients, then each client adjusts its control by the difference between the mean and its own update.

- **Exact** minimizes the regularized quadratic in Equation 6 numerically with SLSQP using the current task updates.
- **Step** takes one simplex-projected gradient step of size 0.05 using the previous task updates, following the time index in Equation 7.
- **FedAvg** averages client parameter changes after training on a fixed weighted sum. The default weights are uniform except for the mixed-task CLI setting above.

For task prioritization, pass `correction=[[2, 0], [0, 0.5]]` or its reversed diagonal to `FederatedTrainer` on Multi-MNIST. A non-diagonal matrix can couple related tasks. For DREAM the applied direction uses the transpose of the correction matrix times the simplex weights. The stored weights are the simplex weights before this transformation.
