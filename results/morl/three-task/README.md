# Three-task MORL study

[Current two-task study with fixed step size](../)

[MO-Ant](#mo-ant) · [MO-HalfCheetah](#mo-halfcheetah) · [MO-Swimmer](#mo-swimmer) · [Sigma selection](#shared-sigma-selection) · [Preference rays](#preference-rays) · [Methods](#methods) · [Rewards](#rewards) · [Reproduction](#reproduction)

**LS, mTche and PMGDA** each train six policies per seed on the same six directions for a given task. Points show the two **undiscounted episode returns** $(L_1,L_2)$. Higher is better on both axes. The dashed rays are equally spaced in angle between the two endpoints of the published PG-MORL front for that task.

![LS, mTche and PMGDA on Ant, HalfCheetah and Swimmer. Each task has six preference rays, three curves and error bars on both return coordinates.](ls-mtche-pmgda.png)

[Full-size figure](ls-mtche-pmgda.png) · [Final evaluations](returns.json) · [Before continuation](initial.json) · [Sigma validation](validation.json) · [Per-update decisions](decisions/) · [Training](../../../scripts/morl_results/train.py) · [Plotting](../../../scripts/morl_results/report.py)

We average the final ten evaluations (updates 631–640) for each training seed. Points and error bars show the mean and sample standard deviation of these three seed averages. Lines connect the means in order of decreasing angle. Overlapping and dominated points are retained. Both axes use the same scale within each panel so equal angular steps remain visible.

### Reading the curves

In the archived runs, PMGDA's mean absolute angle errors were **0.45° on Ant, 0.34° on HalfCheetah and 0.73° on Swimmer**. For each seed and ray we measured the absolute angle between its ten-episode mean and the requested direction, then averaged over the 18 policies per task.

- **Ant.** LS achieves higher mean returns on both axes than PMGDA on five of six rays. At 52.73°, PMGDA trades some first-objective return for a higher second-objective return.
- **HalfCheetah.** PMGDA and mTche nearly overlap. At 69.18° their first returns are 943.52 and 940.56, while LS reaches 2066.21 and falls below the target angle.
- **Swimmer.** PMGDA tracks the rightmost direction but reaches only (36.02, 4.38) at 5.99°. The three rightmost mTche points coincide. The decision logs show that every update selected the first objective on those rays, producing the same policies for each seed.

## Total returns

<!-- BEGIN measured returns -->

**Shared PMGDA setting — $\sigma=0.6$** for all three tasks. Each entry gives the mean ± sample standard deviation across three seeds. Select a task heading to open its full-size figure.

### [MO-Ant](mo-ant.png)

The estimated PG-MORL endpoints are (872.52, 2777.41) and (2680.61, 1137.4). The angular increment is 9.91°.

| Angle | Ray $(w_1,w_2)$ | LS | mTche | PMGDA |
|--:|:--|--:|--:|--:|
| 72.56° | (0.2391, 0.7609) | L₁ 944.10 ± 48.94<br>L₂ 2332.75 ± 97.28 | L₁ 760.24 ± 51.62<br>L₂ 2224.37 ± 208.41 | L₁ 755.66 ± 22.17<br>L₂ 2302.63 ± 29.31 |
| 62.65° | (0.3409, 0.6591) | L₁ 1334.15 ± 108.30<br>L₂ 2169.94 ± 76.16 | L₁ 1028.88 ± 196.43<br>L₂ 1909.53 ± 365.24 | L₁ 970.65 ± 104.46<br>L₂ 1862.37 ± 187.30 |
| 52.73° | (0.4321, 0.5679) | L₁ 1545.24 ± 109.73<br>L₂ 1939.57 ± 242.28 | L₁ 1317.93 ± 257.96<br>L₂ 1696.53 ± 333.92 | L₁ 1495.10 ± 47.93<br>L₂ 1989.81 ± 50.82 |
| 42.82° | (0.5190, 0.4810) | L₁ 1875.76 ± 35.79<br>L₂ 1884.36 ± 56.92 | L₁ 1485.97 ± 251.93<br>L₂ 1391.89 ± 264.47 | L₁ 1785.19 ± 217.81<br>L₂ 1631.11 ± 192.30 |
| 32.91° | (0.6071, 0.3929) | L₁ 2109.86 ± 101.03<br>L₂ 1511.74 ± 70.31 | L₁ 1863.85 ± 157.68<br>L₂ 1256.03 ± 97.71 | L₁ 1926.61 ± 126.91<br>L₂ 1246.67 ± 94.47 |
| 22.99° | (0.7021, 0.2979) | L₁ 2346.66 ± 38.89<br>L₂ 1175.20 ± 60.81 | L₁ 1693.93 ± 412.49<br>L₂ 809.56 ± 192.33 | L₁ 1898.76 ± 484.53<br>L₂ 818.70 ± 221.01 |

### [MO-HalfCheetah](mo-halfcheetah.png)

The estimated PG-MORL endpoints are (500.35, 2499.74) and (2452.61, 1483.18). The angular increment is 9.50°.

| Angle | Ray $(w_1,w_2)$ | LS | mTche | PMGDA |
|--:|:--|--:|--:|--:|
| 78.68° | (0.1668, 0.8332) | L₁ 500.22 ± 0.45<br>L₂ 2498.90 ± 0.63 | L₁ 500.42 ± 0.23<br>L₂ 2497.67 ± 2.36 | L₁ 520.40 ± 1.57<br>L₂ 2492.46 ± 0.91 |
| 69.18° | (0.2755, 0.7245) | L₁ 2066.21 ± 28.96<br>L₂ 2270.05 ± 4.05 | L₁ 940.56 ± 4.63<br>L₂ 2445.98 ± 1.26 | L₁ 943.52 ± 8.35<br>L₂ 2446.17 ± 1.63 |
| 59.67° | (0.3691, 0.6309) | L₁ 2250.13 ± 126.51<br>L₂ 2121.53 ± 43.39 | L₁ 1413.42 ± 5.24<br>L₂ 2399.77 ± 7.80 | L₁ 1398.83 ± 13.26<br>L₂ 2406.11 ± 1.22 |
| 50.17° | (0.4548, 0.5452) | L₁ 2431.22 ± 1.29<br>L₂ 2089.26 ± 39.58 | L₁ 1865.15 ± 13.80<br>L₂ 2232.94 ± 14.61 | L₁ 1881.27 ± 7.70<br>L₂ 2277.47 ± 11.90 |
| 40.67° | (0.5379, 0.4621) | L₁ 2435.39 ± 6.80<br>L₂ 2012.56 ± 27.46 | L₁ 2380.01 ± 52.86<br>L₂ 2052.14 ± 41.52 | L₁ 2359.40 ± 66.03<br>L₂ 2056.59 ± 58.33 |
| 31.16° | (0.6232, 0.3768) | L₁ 2438.73 ± 5.55<br>L₂ 2010.07 ± 63.23 | L₁ 2449.31 ± 1.96<br>L₂ 1509.87 ± 28.04 | L₁ 2432.95 ± 14.32<br>L₂ 1497.47 ± 4.07 |

### [MO-Swimmer](mo-swimmer.png)

The estimated PG-MORL endpoints are (12.59, 149.98) and (258.85, 27.17). The angular increment is 15.84°.

| Angle | Ray $(w_1,w_2)$ | LS | mTche | PMGDA |
|--:|:--|--:|--:|--:|
| 85.20° | (0.0774, 0.9226) | L₁ 30.21 ± 9.74<br>L₂ 149.80 ± 0.20 | L₁ 15.56 ± 4.57<br>L₂ 149.69 ± 0.29 | L₁ 11.98 ± 0.18<br>L₂ 149.95 ± 0.03 |
| 69.36° | (0.2736, 0.7264) | L₁ 35.98 ± 5.53<br>L₂ 149.49 ± 0.15 | L₁ 54.37 ± 1.44<br>L₂ 146.93 ± 0.11 | L₁ 54.95 ± 0.73<br>L₂ 147.45 ± 0.89 |
| 53.52° | (0.4251, 0.5749) | L₁ 43.33 ± 6.09<br>L₂ 149.01 ± 0.38 | L₁ 78.00 ± 23.09<br>L₂ 108.80 ± 30.65 | L₁ 63.85 ± 26.49<br>L₂ 87.86 ± 34.13 |
| 37.68° | (0.5643, 0.4357) | L₁ 69.42 ± 11.76<br>L₂ 143.78 ± 3.05 | L₁ 80.23 ± 24.94<br>L₂ 79.04 ± 4.87 | L₁ 36.19 ± 6.58<br>L₂ 29.76 ± 6.91 |
| 21.83° | (0.7139, 0.2861) | L₁ 86.77 ± 2.03<br>L₂ 136.57 ± 1.04 | L₁ 80.23 ± 24.94<br>L₂ 79.04 ± 4.87 | L₁ 44.98 ± 1.15<br>L₂ 18.43 ± 0.63 |
| 5.99° | (0.9050, 0.0950) | L₁ 91.83 ± 2.84<br>L₂ 127.09 ± 2.52 | L₁ 80.23 ± 24.94<br>L₂ 79.04 ± 4.87 | L₁ 36.02 ± 6.47<br>L₂ 4.38 ± 0.56 |

### Shared sigma selection

Higher validation scores are better. All three tasks contribute equally.

| $\sigma$ | Ant | HalfCheetah | Swimmer | Mean ↑ |
|--:|--:|--:|--:|--:|
| 0.05 | 0.40708 | 0.84379 | -1.44955 | -0.06623 |
| 0.3 | 0.40611 | 0.90546 | 0.00158 | 0.43772 |
| **0.6** | **0.36277** | **0.74339** | **0.30480** | **0.47032** |
| 0.85 | 0.24556 | 0.59726 | 0.29430 | 0.37904 |
| 0.95 | 0.08799 | 0.50352 | 0.29576 | 0.29576 |
| 0.99 | 0.03065 | 0.44153 | 0.29515 | 0.25578 |

<!-- END measured returns -->

## Preference rays

We used the leftmost and rightmost marker centers from the **Ours** row of [Xu et al., supplementary Figure 9](https://people.csail.mit.edu/jiex/papers/PGMORL/supp.pdf#page=9). The precomputed archive linked in the [PG-MORL repository](https://github.com/mit-gfx/PGMORL/tree/71fd9ac1128ca129de4a7c8725d5f650e329379f#precomputed-pareto-results) returned HTTP 404 during this reproduction. These endpoints are **estimates from one published front**. We used them to define the directions and the validation scale. They do not represent measured returns from our runs. The [extraction script](../../../scripts/morl_results/extract_endpoints.py) calibrates each axis separately using the vector tick marks and rounds coordinates to two decimal places.

For a return pair $p=(x,y)$ let $\theta(p)=\mathrm{atan2}(y,x)$. With left and right endpoints $a,b$, the six directions include both endpoints.

$$
\theta_k=\theta(a)+\frac{k}{5}\big(\theta(b)-\theta(a)\big),\quad
u_k=(\cos\theta_k,\sin\theta_k),\quad
w_k=\frac{u_k}{u_{k,1}+u_{k,2}},\quad k=0,\ldots,5.
$$

Each table lists simplex weights for readability. The optimizer uses full precision. We retrained every method on this grid. The previous comparison used equal weight increments and the coordinate axes.

## Methods

**LS** uses $w_1r_{1,t}+w_2r_{2,t}$ with a scalar critic. **mTche** and **PMGDA** first run the current mean-action policy for one complete episode. They use that episode's raw totals for the preference decision. A separate stochastic rollout supplies two generalized advantage estimates (GAE) and two value targets. The decision episode contributes no training samples.

**mTche** maximizes the smaller return-to-weight ratio. Once per update it selects $i^*=\arg\min_i L_i/w_i$ and uses the corresponding GAE column for PPO. This follows the max–min interpretation in [PMGDA, Section IV-C](https://arxiv.org/pdf/2402.09492#page=10).

**PMGDA** uses the distance $h$ from the raw return vector to the positive ray. The implementation follows [Equations 8 and 14–15](https://arxiv.org/pdf/2402.09492#page=5) with the [MORL maximization convention](https://arxiv.org/pdf/2402.09492#page=6). We use a relative tolerance of 0.01 to account for differences in the tasks' return scales.

$$
h(L)=\lVert L-\max(0,u^\top L)u\rVert_2,\qquad
g_i=\nabla_\theta J_i,\qquad
g_h=\sum_i\frac{\partial h}{\partial L_i}g_i.
$$

Each $g_i$ is estimated at the rollout policy using its GAE column in original reward units. Only actor parameters and the log standard deviation enter the gradient calculation.

- **Prediction.** When $h\leq 0.01\lVert L\rVert_2$, project both gradients onto the ray constraint's tangent space and find the minimum-norm convex combination.
- **Correction.** Otherwise maximize the smaller predicted objective gain over the convex hull of the unit directions of $g_1,g_2,-g_h$. The correction must satisfy $g_h^\top v\leq-\sigma\lVert g_h\rVert_2$. The [two-objective solver](../../../scripts/morl_results/pmgda.py) enumerates the vertices of this linear program.

For $v=\alpha_1g_1+\alpha_2g_2$, PPO standardizes the combined advantage $\alpha_1 A_t^1+\alpha_2 A_t^2$ and clips the likelihood ratio once. Equation 14 constrains the proposed direction at the rollout policy. PPO's multiple Adam steps do not guarantee a monotone decrease of the measured ray distance.

### How we chose sigma

We first tested 0.85, 0.95 and 0.99 from [PMGDA, Figure 2](https://arxiv.org/pdf/2402.09492#page=5). As the lowest value led this grid, we added 0.05, 0.30 and 0.60 using the same validation protocol. Each candidate uses all three tasks, six rays and validation seeds 3 and 4. Each run trains for 256 PPO updates. We use the mean of its final ten episodes. Validation and final training use disjoint seeds and fresh initializations.

We adapted the [PBI indicator](https://arxiv.org/pdf/2402.09492#page=7) to maximization. For mean returns $L$ and unit ray $u$, the score rewards progress along the ray and penalizes perpendicular deviation. The larger endpoint norm sets the task scale.

$$
S(L,u)=\frac{u^\top L-8\lvert u_1L_2-u_2L_1\rvert}
{\max(\lVert a\rVert_2,\lVert b\rVert_2)}.
$$

We average the twelve scores per task, then average the three task scores equally. The largest pooled score fixes one sigma for all 54 final PMGDA policies. A preliminary fit at 0.85 was excluded from selection and all final comparisons.

## Rewards

We use the tasks in [Xu et al., Section 4.1](https://proceedings.mlr.press/v119/xu20h/xu20h.pdf#page=6) through LibMOON's [Gymnasium migration](../../../libmoon/problem/morl/pgmorl.py) of the [PG-MORL environments](https://github.com/mit-gfx/PGMORL/tree/71fd9ac1128ca129de4a7c8725d5f650e329379f). The equations below use the applied action $a_t$, its squared magnitude $c_t=\sum_j a_{t,j}^2$ and velocities measured over one control step.

| Task | $r_{1,t}$ | $r_{2,t}$ |
|:--|:--|:--|
| MO-Ant-v2 | $v_x+1-0.5c_t$ | $v_y+1-0.5c_t$ |
| MO-HalfCheetah-v2 | $\min(4,v_x)+1$ | $5-c_t$ |
| MO-Swimmer-v2 | $v_x$ | $0.3-0.15c_t$ |

For Ant, $v_x$ and $v_y$ use the torso's displacement. For HalfCheetah and Swimmer, $v_x$ uses the root's displacement. Each coordinate sums the original rewards up to termination or the 500-step limit.

$$
L_i=\sum_{t=0}^{T-1}r_{i,t},\qquad i\in\{1,2\},\quad T\leq 500.
$$

## Reproduction

Redraw from the recorded returns, check all preference decisions and recompute the pooled validation ranking from the repository root.

~~~bash
python -m scripts.morl_results.report
~~~

To repeat endpoint extraction, install PyMuPDF and run the following with the [supplementary PDF](https://people.csail.mit.edu/jiex/papers/PGMORL/supp.pdf) (SHA-256 `4d196456f4caa4175744c2cbc2e11b6470b5099e04e717e28784f317f9a9b887`).

~~~bash
python -m scripts.morl_results.extract_endpoints supp.pdf
~~~

To retrain, use a fresh directory. The four-GPU runner accepts `--cpu` for a machine without CUDA. Worker counts can be adjusted.

~~~bash
python -m pip install -e ".[morl]"
python -m scripts.morl_results.four_gpu tune --root work/morl --workers 36
python -m scripts.morl_results.four_gpu fit --root work/morl --method pmgda --workers 36
python -m scripts.morl_results.four_gpu fit --root work/morl --method ls --cpu --workers 12
python -m scripts.morl_results.four_gpu fit --root work/morl --method mtche --cpu --workers 12
python -m scripts.morl_results.replay --runs work/morl/continued/pmgda
python -m scripts.morl_results.report --runs work/morl --output work/morl/report
~~~

- **Coverage.** Three tasks × three methods × six rays × seeds 0, 1 and 2 give 162 independent final policies and 1,620 final evaluation episodes. There are 216 additional validation policies.
- **Training budget.** Each policy trains for 512 updates and continues for another 128. Each update uses 8 environments × 256 steps for 1,310,720 training transitions per final policy. This count excludes evaluation and the separate decision episodes for PMGDA and mTche.
- **PPO.** Actor and critic each have two 64-unit tanh layers. Each update uses 8 epochs, minibatches of 256, GAE with $\gamma=0.99$ and $\lambda=0.95$, a clip ratio of 0.2 and a gradient norm limit of 0.5. The value targets use running scales. PMGDA restores raw units before mixing advantages.
- **Continuation.** We reload the actor and critic, freeze the observation statistics, reset Adam and the running reward scales, and offset the random seed by 512. The learning rate decays linearly toward 10% of its starting value in each stage, starting at $3\times10^{-4}$ and $5\times10^{-5}$ respectively.
- **Records.** The [decision histories](decisions/) include the raw totals and length of each complete preference episode. For mTche, `active` identifies the chosen objective (0 or 1). For PMGDA, `decrease` holds the normalized correction in Equation 14, with `null` for tangent prediction.
- **Runtime.** MuJoCo 3.3.7, Gymnasium 1.2.3 and NumPy 1.26.4. PMGDA ran with four A100 GPUs for the PPO optimizer. LS and mTche ran on CPU. The servers supplied PyTorch 2.7.0 and 2.9.1, outside the package's default range. Short training and replay tests also ran locally with PyTorch 2.6.0. Training results can vary across builds.
