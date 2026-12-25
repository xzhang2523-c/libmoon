# CPU baselines for multi-task learning

[MTL report](README.md) · [Image classification](#two-label-image-classification) · [Fairness classification](#fairness-classification) · [Reproduction](#reproduce-the-experiments) · [Code](../../scripts/mtl_results/)

Each entry is the **mean ± sample standard deviation** over seeds 0, 1 and 2 on a fixed test split. Click a dataset name to inspect its seed-level counts. We used the final epoch without model or threshold selection. The comparisons cover 18 two-head networks and 45 binary classifiers.

See the [ten-solver test loss plots](README.md#adult) for the new experiments. The tables here use the earlier CPU runs.

## Two-label image classification

Each 36 × 36 image contains two digits or two garments. Left and Right give the percentage classified correctly by each head. Mean averages the two percentages. **Both** counts an image only when both labels are correct.

<!-- image -->

| Dataset | Method | Left ↑ | Right ↑ | Mean ↑ | Both ↑ |
|---|---|---:|---:|---:|---:|
| [MultiMNIST](mnist.json) | LS | 86.69 ± 0.65 | 83.78 ± 0.73 | 85.24 ± 0.66 | 73.19 ± 1.08 |
| [MultiMNIST](mnist.json) | MGDA | 86.92 ± 0.35 | 82.93 ± 0.38 | 84.93 ± 0.34 | 72.63 ± 0.57 |
| [MultiMNIST](mnist.json) | PCGrad | 86.72 ± 0.73 | 83.82 ± 0.77 | 85.27 ± 0.71 | 73.20 ± 1.24 |
| [Multi-Fashion-MNIST](fashion.json) | LS | 71.36 ± 0.72 | 70.38 ± 0.56 | 70.87 ± 0.10 | 50.01 ± 0.26 |
| [Multi-Fashion-MNIST](fashion.json) | MGDA | 72.35 ± 0.61 | 70.43 ± 1.18 | 71.39 ± 0.35 | 50.80 ± 0.43 |
| [Multi-Fashion-MNIST](fashion.json) | PCGrad | 71.51 ± 0.92 | 70.42 ± 0.83 | 70.96 ± 0.10 | 50.17 ± 0.37 |

<!-- /image -->

We used the [ParetoMTL image pairs](https://github.com/Xi-L/ParetoMTL/tree/0407f354407444f48e405da41950b1b19bc56ce8/multiMNIST/data) with all 120,000 training and 20,000 test images per dataset. Multi-Fashion-MNIST uses two garments. We divided grayscale pixels by 255 and applied no augmentation.

[MultiMNISTTrainer](../../libmoon/model/multimnist_training.py) trains [MultiLeNet](../../libmoon/model/lenet.py) (`pmtl_2019`) for three epochs with two cross-entropy losses. LS averages them. MGDA computes weights from shared-parameter gradients and applies them to both losses, including the private heads. PCGrad sums projected shared gradients and leaves each head's own gradient intact. This short training budget compares methods at equal update counts. The [conditional MultiMNIST runs](README.md#image) use validation hypervolume and a different training protocol.

## Fairness classification

A single classifier predicts a binary outcome. Its two training objectives are binary cross-entropy (BCE) and the absolute difference between the two groups' mean predicted probabilities in a batch. BCE alone provides the control. LS (λ) minimizes BCE plus λ times this difference. MGDA and PCGrad combine the two gradients over all classifier parameters. A batch with only one group uses BCE alone.

<!-- fairness -->

| Dataset | Method | Accuracy ↑ | DP ↓ | TPR gap ↓ | FPR gap ↓ | EOdds ↓ | BCE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| [Credit](credit.json) | BCE | 81.81 ± 0.03 | 3.30 ± 0.13 | 2.46 ± 0.57 | 1.45 ± 0.05 | 2.46 ± 0.57 | 0.439 ± 0.002 |
| [Credit](credit.json) | LS (0.25) | 81.80 ± 0.10 | 2.98 ± 0.31 | 1.92 ± 0.97 | 1.26 ± 0.12 | 2.03 ± 0.80 | 0.438 ± 0.002 |
| [Credit](credit.json) | LS (1) | 81.78 ± 0.14 | 2.56 ± 0.37 | 1.31 ± 0.49 | 1.18 ± 0.02 | 1.42 ± 0.36 | 0.438 ± 0.002 |
| [Credit](credit.json) | MGDA | 81.30 ± 0.58 | 1.93 ± 0.28 | 0.66 ± 0.52 | 0.73 ± 0.16 | 0.92 ± 0.12 | 0.444 ± 0.002 |
| [Credit](credit.json) | PCGrad | 81.77 ± 0.13 | 2.42 ± 0.29 | 0.84 ± 0.55 | 1.08 ± 0.07 | 1.19 ± 0.25 | 0.439 ± 0.002 |
| [Adult](adult.json) | BCE | 85.65 ± 0.13 | 17.53 ± 1.44 | 7.81 ± 1.78 | 7.03 ± 0.94 | 7.84 ± 1.73 | 0.317 ± 0.001 |
| [Adult](adult.json) | LS (0.25) | 85.14 ± 0.19 | 9.23 ± 1.09 | 13.38 ± 2.04 | 1.53 ± 0.58 | 13.38 ± 2.04 | 0.323 ± 0.002 |
| [Adult](adult.json) | LS (1) | 83.85 ± 0.09 | 1.84 ± 0.67 | 27.10 ± 2.01 | 3.69 ± 0.43 | 27.10 ± 2.01 | 0.354 ± 0.001 |
| [Adult](adult.json) | MGDA | 83.95 ± 0.44 | 2.03 ± 1.21 | 26.41 ± 2.29 | 3.68 ± 0.83 | 26.41 ± 2.29 | 0.351 ± 0.005 |
| [Adult](adult.json) | PCGrad | 83.71 ± 0.23 | 1.25 ± 0.45 | 28.46 ± 0.89 | 4.00 ± 0.46 | 28.46 ± 0.89 | 0.358 ± 0.003 |
| [COMPAS](compas.json) | BCE | 67.29 ± 0.14 | 13.22 ± 0.60 | 8.97 ± 2.39 | 8.09 ± 1.93 | 10.22 ± 0.23 | 0.604 ± 0.002 |
| [COMPAS](compas.json) | LS (0.25) | 67.10 ± 0.19 | 12.53 ± 0.94 | 9.39 ± 1.18 | 6.87 ± 0.94 | 9.39 ± 1.18 | 0.606 ± 0.002 |
| [COMPAS](compas.json) | LS (1) | 64.99 ± 0.49 | 12.02 ± 1.55 | 8.56 ± 1.74 | 7.66 ± 1.37 | 8.56 ± 1.74 | 0.623 ± 0.002 |
| [COMPAS](compas.json) | MGDA | 64.56 ± 0.12 | 10.57 ± 0.99 | 8.49 ± 3.41 | 5.62 ± 1.88 | 9.29 ± 2.03 | 0.627 ± 0.003 |
| [COMPAS](compas.json) | PCGrad | 65.05 ± 0.79 | 11.15 ± 2.22 | 8.14 ± 2.17 | 6.50 ± 2.16 | 8.14 ± 2.17 | 0.625 ± 0.001 |

<!-- /fairness -->

Accuracy is a percentage. Gaps are absolute differences in **percentage points** between the two recorded sex groups. We turn probabilities of 0.5 or higher into positive predictions before computing the [group metrics](../../libmoon/metrics/fairness.py). BCE is mean test log loss in natural units.

| Metric | Calculation within one test run |
| --- | --- |
| DP | Gap in positive prediction rates, (TP + FP) / N |
| TPR gap | Gap in true positive rates, TP / (TP + FN) |
| FPR gap | Gap in false positive rates, FP / (FP + TN) |
| EOdds | Larger of the TPR and FPR gaps, taken **before** averaging over seeds |

On Adult, moving from BCE to LS (1) reduced the positive prediction rate gap from 17.53 to 1.84 points. The true positive rate gap rose from 7.81 to 27.10 points. The groups received positive predictions at more similar rates, but the classifier identified different fractions of each group's actual positives.

### Splits and labels

| Dataset | Positive label | Group column | Train | Validation | Test |
| --- | --- | --- | ---: | ---: | ---: |
| [Credit](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | Default next month | `SEX` | 21,000 | 3,000 | 6,000 |
| [Adult](https://archive.ics.uci.edu/dataset/2/adult) | Annual income over $50,000 | `gender` | 34,188 | 4,885 | 9,769 |
| [COMPAS](https://github.com/propublica/compas-analysis) | Recorded two-year recidivism | `sex` | 4,319 | 618 | 1,235 |

The [tabular loaders](../../libmoon/problem/mtl/loaders/) split rows 70/10/20 with random state 1 and fit the encoder and scaler on training rows. Validation rows are unused. Group 0 corresponds to male and group 1 to female in the source encodings. The group column is excluded from model inputs. Credit also excludes the ID. The COMPAS `baseline` uses age, charge degree, race, age category and prior count after the repository's retrospective cohort filter. It excludes outcome fields from the predictors. These are retrospective research comparisons. They do not establish fairness across other groups or suitability for individual decisions.

The [M1 network](../../libmoon/model/fair_model.py) has two 128-unit ReLU hidden layers and one logit. Each model trains for ten epochs. All five tasks use CPU float32 Adam, a learning rate of 0.001, batches of 256 and the final partial batch. Within each dataset, methods share initial parameters and minibatch order for a given seed.

## Reproduce the experiments

From the repository root, install the [library](../../README.md#install-the-bundled-wheel) and supply the data locally. The runner checks the [SHA-256 values](../../scripts/mtl_results/__init__.py) before loading any file. Use the original author files for the two trusted pickle inputs. CSV checks normalize CRLF to LF.

- Place [the two ParetoMTL files](https://drive.google.com/drive/folders/1VnmCmBAVh8f_BKJg1KYx-E137gBLXbGG) at `DATA/multi_mnist.pickle` and `DATA/multi_fashion.pickle`.
- Copy `credit/credit.csv`, `adult/adult.csv` and `compas/compas.csv` from the [pinned LibMOON data directory](https://github.com/xzhang2523/libmoon/tree/566f85abbe602feb3d67f0fc0c6256b760ff997d/libmoon/problem/mtl/mtl_data) into `DATA/`, preserving subdirectories.

```bash
python -m scripts.mtl_results.run --data DATA --output new-mtl
python -m scripts.mtl_results.report --input new-mtl --write
```

To run only the tabular tasks, append `--tasks credit adult compas` to the training command. The combined report requires all five JSON files. The Linux CPU runs used PyTorch 2.6.0+cpu, NumPy 1.26.4, pandas 2.3.3 and scikit-learn 1.6.1. MultiMNIST used Python 3.11.4. The other four datasets used Python 3.12.11. Each image run used four PyTorch threads and each tabular run used one. Hardware and library versions can affect floating-point results.

The published runs used CPUs. To run the two image datasets on four CUDA devices, use `python -m scripts.mtl_results.four_gpu --data DATA --output new-mtl`. Each model trains on one device. The launcher distributes the 18 independent runs, checks all four workers and merges the counts by seed. Choose a separate output directory when comparing devices.

To check the published tables from the saved aggregate counts without training or downloading data, run the following command.

```bash
python -m scripts.mtl_results.report
```
