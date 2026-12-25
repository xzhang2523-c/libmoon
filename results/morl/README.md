# Multi-objective reinforcement learning

[Six-seed results](#six-seed-results) · [Why tune σ?](#why-tune-sigma) · [Reproduction](#reproduction) · [Earlier three-task study](three-task/)

We compared linear scalarization (LS), modified Tchebycheff (mTche) and PMGDA ($\sigma=0.1$) on MO-Ant and MO-HalfCheetah. All three methods used a fixed Adam step size of **0.0002**. PMGDA's mean hypervolume was **2.62%** below LS on Ant and **1.27%** above LS on HalfCheetah.

![Six target rays and total-return pairs for LS, mTche and PMGDA with sigma 0.1. PMGDA comes close to LS on Ant and covers more directions on HalfCheetah.](figures/returns.png)

[Full-size PNG](figures/returns.png) · [Vector PDF](figures/returns.pdf) · [Returns by ray](data/comparison/by-ray.csv) · [Scores by seed](data/comparison/by-seed.csv) · [Evaluation episodes](data/comparison/episodes.csv)

Each point shows the two **undiscounted episode returns** $(L_1,L_2)$, both maximized. Dashed lines show the six requested directions. Error bars give one sample standard deviation across six training seeds. Lines connect points in preference order, including dominated points.

## Six-seed results

Hypervolume (HV) measures the area covered by the six return pairs relative to the origin. Higher is better. Mean absolute angle error measures how closely each return vector follows its assigned ray. Lower is better.

| Method | Ant HV ↑ | Ant error ↓ | HalfCheetah HV ↑ | HalfCheetah error ↓ |
| :-- | --: | --: | --: | --: |
| LS | 4.963 ± 0.183 | 2.39° | 5.663 ± 0.026 | 11.08° |
| mTche | 4.335 ± 0.164 | 0.84° | 5.660 ± 0.041 | 0.12° |
| **PMGDA (σ = 0.1)** | **4.833 ± 0.169** | **1.64°** | **5.735 ± 0.048** | **1.33°** |

HV is in millions, reported as mean ± sample standard deviation. [Paired results for all six seeds](data/comparison/by-seed.csv) include each method's HV and angle error.

- **MO-Ant.** At $\sigma=0.1$, PMGDA exceeded mTche by 11.49% in mean HV and beat LS on 2 of 6 seeds. The paired bootstrap interval for the change relative to LS was −6.50% to +1.07%. These runs do not establish a win over LS.
- **MO-HalfCheetah.** PMGDA exceeded mTche by 1.32% in mean HV and beat LS on all 6 seeds. The paired interval relative to LS was +0.69% to +1.97%. Here mTche had the smallest angle error, 0.12°.

We resampled the six paired seeds together across methods, enumerated all 46,656 ordered resamples and took the 2.5th and 97.5th percentiles of the percentage change in mean HV. These intervals describe variation across a small set of seeds.

## Why tune sigma

**The difficulty of matching a preference can vary across problems.** For a target ray with positive unit direction $u$, exact preference matching means that the return vector satisfies $L=c u$ for some $c>0$. Two policies can have identical angle error and very different returns. A policy with high returns can also miss the requested direction. We therefore report both HV and angle error. Alignment alone does not establish Pareto optimality.

**Modified Tchebycheff (mTche).** For the standard max–min rule used here, we fix the positive preference weights $w$ and optimize

$$
\max_\theta \min_{i\in\{1,2\}} \frac{L_i(\theta)}{w_i}.
$$

Each update uses the generalized advantage estimate (GAE) of the objective with the smaller return-to-weight ratio. As the ratios cross, the active objective can switch. Once the ray is fixed, this rule has **no separate parameter controlling the strength of preference correction**. All methods still have proximal policy optimization (PPO) hyperparameters, including the learning rate.

**PMGDA.** We measure the distance to the positive ray using $h(L)=\lVert L-\max(0,u^\top L)u\rVert_2$, where $u$ has unit length. Outside a band of 1% of the return norm, the [correction step](../../scripts/morl_results/pmgda.py) imposes [Equation 14 of the PMGDA paper](https://arxiv.org/pdf/2402.09492#page=5) on the proposed direction $v$.

$$
\nabla_\theta h^\top v \le -\sigma \lVert \nabla_\theta h \rVert_2 .
$$

A larger $\sigma$ requires a stronger first-order reduction in the distance to the ray. A smaller $\sigma$ leaves more feasible directions for improving returns. Inside the band, PMGDA uses a tangent prediction step. The constraint applies to the proposed direction before PPO clipping and Adam updates, so the observed angle need not decrease at every update.

**We can tune how strongly PMGDA pursues exact alignment while keeping the target preferences fixed.** When tight alignment costs too much return, we can relax the correction. When precise matching matters more, we can require a stronger correction.

## Returns by preference

The two lines in each cell give $L_1$ and $L_2$ in that order. Each task uses six angles spaced uniformly between its [estimated PG-MORL endpoints](three-task/#preference-rays), including both endpoints. All methods use the same rays within a task. The displayed weights sum to one up to rounding.

### MO-Ant

| Angle | Weights | LS | mTche | PMGDA (σ = 0.1) |
| :-- | --: | --: | --: | --: |
| 72.56° | (0.2391, 0.7609) | 899.82 ± 38.03<br>2442.28 ± 45.62 | 769.17 ± 60.32<br>2257.14 ± 202.90 | 857.43 ± 60.39<br>2334.33 ± 169.33 |
| 62.65° | (0.3409, 0.6591) | 1311.17 ± 55.47<br>2324.91 ± 55.10 | 1169.30 ± 49.80<br>2191.63 ± 118.01 | 1204.96 ± 46.12<br>2253.81 ± 62.00 |
| 52.73° | (0.4321, 0.5679) | 1613.82 ± 102.34<br>2099.60 ± 95.99 | 1493.56 ± 107.75<br>1942.23 ± 129.59 | 1579.06 ± 49.60<br>2138.67 ± 69.55 |
| 42.82° | (0.5190, 0.4810) | 1937.74 ± 123.98<br>1852.00 ± 153.31 | 1770.67 ± 129.00<br>1623.12 ± 111.11 | 1938.42 ± 64.30<br>1864.03 ± 93.07 |
| 32.91° | (0.6071, 0.3929) | 2187.40 ± 69.24<br>1539.80 ± 91.14 | 2022.40 ± 173.56<br>1336.57 ± 114.12 | 2192.71 ± 79.64<br>1452.33 ± 54.57 |
| 22.99° | (0.7021, 0.2979) | 2350.73 ± 114.81<br>1144.08 ± 48.12 | 2195.93 ± 123.81<br>991.48 ± 37.84 | 2343.57 ± 69.05<br>1083.41 ± 26.54 |

### MO-HalfCheetah

| Angle | Weights | LS | mTche | PMGDA (σ = 0.1) |
| :-- | --: | --: | --: | --: |
| 78.68° | (0.1668, 0.8332) | 901.90 ± 505.45<br>2455.32 ± 52.23 | 500.46 ± 0.24<br>2498.97 ± 0.38 | 557.20 ± 84.39<br>2485.95 ± 15.77 |
| 69.18° | (0.2755, 0.7245) | 2112.49 ± 42.12<br>2278.11 ± 8.18 | 939.44 ± 10.21<br>2445.46 ± 0.82 | 935.96 ± 24.00<br>2446.35 ± 3.02 |
| 59.67° | (0.3691, 0.6309) | 2354.50 ± 133.82<br>2117.18 ± 22.14 | 1411.91 ± 1.49<br>2407.22 ± 1.92 | 1424.73 ± 21.93<br>2408.05 ± 3.41 |
| 50.17° | (0.4548, 0.5452) | 2439.89 ± 2.56<br>2117.84 ± 18.06 | 1880.16 ± 21.94<br>2257.19 ± 23.93 | 1895.61 ± 13.25<br>2305.82 ± 12.72 |
| 40.67° | (0.5379, 0.4621) | 2443.07 ± 0.93<br>2097.77 ± 28.28 | 2388.34 ± 42.00<br>2055.55 ± 34.35 | 2396.15 ± 54.32<br>2136.12 ± 33.48 |
| 31.16° | (0.6232, 0.3768) | 2446.69 ± 2.11<br>2058.76 ± 29.99 | 2451.46 ± 0.88<br>1501.87 ± 6.51 | 2450.95 ± 1.46<br>1754.23 ± 170.15 |

## Reproduction

[Download the fixed-step code and raw records](reproduction.zip) · [Episode-level CSV](data/comparison/episodes.csv) · [Earlier three-task study with a decaying learning rate](three-task/)

1. Extract the ZIP into a fresh directory. Use Python 3.11 or 3.12 with NumPy, PyTorch and Matplotlib. Run the following commands from the extracted directory.

~~~bash
python audit.py . test
python draw.py . report
~~~

2. Open `report/report.html` to inspect paired HV values and regenerated plots. The archive includes the fixed-step trainer and a single-policy training example. Retraining also requires Gymnasium 1.2.3 and MuJoCo 3.3.7.

The linked CSV files cover the three methods in the table. The ZIP contains the training code and the full archive of 648 policy records. Its SHA-256 is `3a87b97fcbb59bfb5c38a4c8be281c52231d57afa9a58e9785c88fc814048e27`.

**Training.** Each policy received 640 PPO updates of 8 environments × 256 steps, or 1,310,720 training transitions. We used 8 epochs per update, minibatches of 256, a clipping threshold of 0.2 and GAE with $\gamma=0.99$ and $\lambda=0.95$. We matched hardware and software versions within each task, ray and seed. [Episode records](data/comparison/episodes.csv) identify CPU or CUDA and PyTorch version.

**Preference decisions.** LS uses weighted per-step rewards. PMGDA and mTche use the current mean-action policy's **complete episode totals** to assess the preference before each update. A separate stochastic rollout supplies the two GAE columns for PPO. PMGDA combines the advantages in raw reward units before standardization and clipping. The decision episodes never enter the training batch.

**Evaluation.** We report results for seeds 0–5. We average ten deterministic evaluations per policy, one at each of updates 631–640 with the same reset seed. The six means per seed define its HV. Angle error is the absolute difference between the target angle and the angle of each policy's mean return vector, averaged over rays and seeds. We reused the fixed-step reference runs with identical seeds, rays, optimizer settings and budget. The [three-task archive](three-task/) used a different learning rate schedule, so its numbers do not enter this comparison.
