# Continuous control problems

[All problems](../../README.md#problems) · [Environment code](../../libmoon/problem/morl/pgmorl.py) · [Xu et al. (2020)](https://proceedings.mlr.press/v119/xu20h.html)

Maximize every component of the expected undiscounted episode return. The episode ends at termination or at the time limit.

$$
J(\pi)=\mathbb{E}_{\pi}\!\left[\sum_{t=0}^{T-1}r_t\right],\qquad
v_x=\frac{x_{t+1}-x_t}{\Delta t},\quad v_y=\frac{y_{t+1}-y_t}{\Delta t},\quad c=\sum_j a_{t,j}^2.
$$

Here $a_t$ is the applied action. The Pareto set (PS) consists of nondominated policies. The Pareto front (PF) consists of their expected return vectors. Sample averages provide empirical estimates. The environments do not supply exact fronts or optimal policies.

## MO-Ant

`MO-Ant-v2` · 8 controls · 500 steps. Use the torso velocities along the two horizontal axes.

$$
r_t=(v_x+1-0.5c,\ v_y+1-0.5c).
$$

**PS** — Policies that trade off travel in the two directions under the same action cost.

**PF** — Nondominated pairs of net returns along the two axes.

[MO-Ant six-seed results](../../results/morl/README.md#six-seed-results)

## MO-HalfCheetah

`MO-HalfCheetah-v2` · 6 controls · 500 steps. The forward speed reward saturates at 4. A pitch magnitude of $50^\circ$ or more ends the episode.

$$
r_t=(\min(4,v_x)+1,\ 5-c).
$$

**PS** — Nondominated running policies balancing capped speed and action cost.

**PF** — Nondominated pairs of speed and energy returns.

[MO-HalfCheetah six-seed results](../../results/morl/README.md#six-seed-results)

## MO-Hopper

`MO-Hopper-v2` and `MO-Hopper-v3` · 3 controls · 500 steps. Define $s=1.5v_x$, height gain $h=12(q_{1,t+1}-q_{1,0})$ using the simulator’s zero-based height index, and $b=1-0.0002c$. Action limits are $\pm(2,2,4)$.

$$
\begin{aligned}
r_t^{\mathrm{v2}}&=(s+b,\ h+b),\\
r_t^{\mathrm{v3}}&=(s+1,\ h+1,\ 5-c).
\end{aligned}
$$

**PS** — Nondominated hopping policies for the selected environment version.

**PF** — Speed and height returns in v2. In v3 energy is a separate third coordinate. Compute the nondominated subset separately for each version.

## MO-Walker2d

`MO-Walker2d-v2` · 6 controls · 500 steps. Forward velocity is measured over one simulator step.

$$
r_t=(v_x+1,\ 5-c).
$$

**PS** — Nondominated walking policies balancing forward progress and effort.

**PF** — Nondominated pairs of accumulated forward and energy rewards.

## MO-Swimmer

`MO-Swimmer-v2` · 2 controls · 500 steps. The [Gymnasium v5 workflow](../MORL_ENVIRONMENT_AND_WORKFLOW.md) uses a different reward convention.

$$
r_t^{\mathrm{v2}}=(v_x,\ 0.3-0.15c),\qquad r_t^{\mathrm{v5}}=(v_x,-c).
$$

**PS** — Nondominated swimming policies for the selected reward convention.

**PF** — Nondominated speed and effort returns. Compare policies within one version and horizon.

## MO-Humanoid

`MO-Humanoid-v2` · 17 controls · 1,000 steps. Measure forward velocity at the center of mass. Use the simulator control vector $u_t$ (`data.ctrl`) for effort.

$$
r_t=\left(1.25\,v_x^{\mathrm{COM}}+3,\ 6-4\sum_j u_{t,j}^2\right).
$$

**PS** — Nondominated locomotion policies balancing center-of-mass motion and control effort.

**PF** — Nondominated pairs of forward and control returns.
