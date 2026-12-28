# Multi-task learning problems

[All problems](../../README.md#problems) · [Objective code](../../libmoon/problem/mtl/objectives.py) · [Experiments](../../results/mtl/README.md)

Both losses are minimized. A Pareto set (PS) consists of model parameters for which no other model improves one loss without worsening the other. Its image in loss space is the Pareto front (PF). The experiments estimate that front on a fixed test set of size $N$. No analytical front is assumed.

## MultiMNIST

Classify two overlapping digits in each image. The report uses head 1 for the bottom-right object and head 2 for the upper-left object. Let $p_{ij}$ be the class distribution of head $j$ for image $i$.

$$
L_j(\theta)=-\frac{1}{N}\sum_{i=1}^N\log p_{ij}(y_{ij}\mid\theta),\qquad j\in\{1,2\}.
$$

**PS** — Shared network and head parameters that are nondominated for the two digit classification losses.

**PF** — The nondominated pairs $(L_1,L_2)$ across trained models. Different parameters can yield the same pair.

[MultiMNIST loss pairs](../../results/mtl/README.md#multimnist) · [Label order](../../results/mtl/README.md#paired-image-classification)

## Multi-Fashion-MNIST

Classify two overlapping clothing items in each image. The report uses head 1 for the bottom-right object and head 2 for the upper-left object. Let $p_{ij}$ be the class distribution of head $j$ for image $i$.

$$
L_j(\theta)=-\frac{1}{N}\sum_{i=1}^N\log p_{ij}(y_{ij}\mid\theta),\qquad j\in\{1,2\}.
$$

**PS** — Shared network and head parameters that are nondominated for the two clothing classification losses.

**PF** — The nondominated pairs $(L_1,L_2)$ across trained models. Different parameters can yield the same pair.

[Multi-Fashion-MNIST loss pairs](../../results/mtl/README.md#multi-fashion-mnist) · [Label order](../../results/mtl/README.md#paired-image-classification)

## Adult

Predict income while reducing the relaxed difference in equality of opportunity. Use sigmoid probability $p_i$, binary label $y_i$ and recorded sex group $a_i$. Both losses divide by the full test set size.

$$
\begin{aligned}
L_1(\theta)&=-\frac{1}{N}\sum_{i=1}^N\big[y_i\log p_i+(1-y_i)\log(1-p_i)\big],\\
L_2(\theta)&=\frac{1}{N}\left|\sum_{i:a_i=0,\,y_i=1}\tanh(p_i)-\sum_{i:a_i=1,\,y_i=1}\tanh(p_i)\right|.
\end{aligned}
$$

**PS** — Classifier parameters that are nondominated for Adult cross-entropy and the group disparity above.

**PF** — The nondominated $(L_1,L_2)$ pairs on the same split. Only models evaluated under the same protocol are comparable.

[Adult results](../../results/mtl/README.md#adult) · [Separate hyperparameter search](../ADULT_MOBO.md)

## Credit

Predict credit risk while reducing the relaxed difference in equality of opportunity. Use sigmoid probability $p_i$, binary label $y_i$ and recorded sex group $a_i$. Both losses divide by the full test set size.

$$
\begin{aligned}
L_1(\theta)&=-\frac{1}{N}\sum_{i=1}^N\big[y_i\log p_i+(1-y_i)\log(1-p_i)\big],\\
L_2(\theta)&=\frac{1}{N}\left|\sum_{i:a_i=0,\,y_i=1}\tanh(p_i)-\sum_{i:a_i=1,\,y_i=1}\tanh(p_i)\right|.
\end{aligned}
$$

**PS** — Classifier parameters that are nondominated for Credit cross-entropy and the group disparity above.

**PF** — The nondominated $(L_1,L_2)$ pairs on the same split. Only models evaluated under the same protocol are comparable.

[Credit results](../../results/mtl/README.md#credit)

## COMPAS

Predict recidivism while reducing the relaxed difference in equality of opportunity. Use sigmoid probability $p_i$, binary label $y_i$ and recorded sex group $a_i$. Both losses divide by the full test set size.

$$
\begin{aligned}
L_1(\theta)&=-\frac{1}{N}\sum_{i=1}^N\big[y_i\log p_i+(1-y_i)\log(1-p_i)\big],\\
L_2(\theta)&=\frac{1}{N}\left|\sum_{i:a_i=0,\,y_i=1}\tanh(p_i)-\sum_{i:a_i=1,\,y_i=1}\tanh(p_i)\right|.
\end{aligned}
$$

**PS** — Classifier parameters that are nondominated for COMPAS cross-entropy and the group disparity above.

**PF** — The nondominated $(L_1,L_2)$ pairs on the same split. Only models evaluated under the same protocol are comparable.

[COMPAS results](../../results/mtl/README.md#compas)
