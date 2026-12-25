# 多目标强化学习

[方法目录](README.md) · [支持范围](../docs/MORL_BASELINES.md) · [策略指标](../libmoon/solver/morl/policy_metrics.py)

每步获得向量奖励 $r_t$。本章统一写成最大化。令 $\pi$ 是策略， $w$ 是回报权重， $\gamma$ 是折扣因子。

$$
V^\pi=\mathbb E_\pi\left[\sum_{t=0}^{T-1}\gamma^t r_t\right],\qquad
U_w(\pi)=w^\top V^\pi.
$$

训练中的折扣价值、评估时的原始回报和归一化后的比较值需分别记录。以下给出各策略更新或选择的核心关系，完整训练预算和回放机制见对应工作流。强化学习结果不属于 VLMOP2 图表。

## 固定偏好 PPO

[PreferencePPO](../libmoon/solver/morl/ppo.py) 把向量优势变为 $A_t=w^\top\widehat A_t$。令 $q_t$ 为新旧策略在同一动作上的概率密度比，将它截到区间 $[1-\epsilon,1+\epsilon]$ 得到 $\bar q_t$。策略部分最大化

$$
\mathbb E_t[\min(q_tA_t,\bar q_t A_t)].
$$

这里固定一组权重。要得到多种偏好下的独立策略，可以用不同权重分别训练。价值损失和熵项由训练器另行计算。

## PG-MORL

[PG-MORL](../libmoon/solver/morl/pgmorl_baselines_workflow.py) 在多个偏好任务上做策略梯度更新。对当前策略和候选训练权重，性能预测器可写成

$$
\widehat V_{k,w}^{\mathrm{next}}=V^{\pi_k}+\widehat{\Delta V}(V^{\pi_k},w).
$$

预测结果用于选择下一轮的策略和权重组合。策略通过实际环境交互更新，档案按观测回报保留非支配策略。当前接口返回离散档案，未实现论文最后的策略族插值。

## CAPQL

[CAPQL](../libmoon/solver/morl/capql_baselines.py) 训练共享的偏好条件策略 $\pi_\theta(a\mid s,w)$，使用向量 Q 值。其条件 SAC 策略目标可写为最小化

$$
\mathbb E\left[\alpha\log\pi_\theta(a\mid s,w)-w^\top Q(s,a,w)\right].
$$

第一项鼓励探索，第二项衡量当前权重下的回报。外部后端用角度采样生成偏好。一次训练后可用同一个 actor 查询不同条件。

## MORL/D

[MORL/D](../libmoon/solver/morl/morld_workflow.py) 为每组权重保留独立策略，共享经验回放。用线性分解表示第 $k$ 个任务，

$$
\pi_k^{\ast}\in\arg\max_\pi (w^k)^\top V^\pi.
$$

后端使用多目标 SAC 学习子策略。双目标任务可用 PSA 调整权重，三目标 Hopper 使用固定权重配置。保存策略档案时区分可用于推理的 actor 和恢复训练所需的完整状态。

## GPI-LS

[GPI-LS](../libmoon/solver/morl/gpils_workflow.py) 使用已有策略的值函数，在新权重下比较候选动作。令 $\mathcal P$ 为已有策略集， $\mathcal A(s)$ 为连续动作接口提供的候选。

$$
a^{\ast}(s,w)\in\arg\max_{a\in\mathcal A(s)}\max_{\pi\in\mathcal P}w^\top Q^\pi(s,a).
$$

线性支持集的当前包络是 $L(w)=\max_{\pi\in\mathcal P}w^\top V^\pi$。线性支持选择根据已有回报确定下一权重，学习器再执行策略更新。这里的动作比较是在模型给出的候选中进行，不能据此保证已找到全连续动作空间的全局最优值。
