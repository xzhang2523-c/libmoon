# LibMOON+ 方法手册

从同一个双目标问题出发，先看**如何选解**，再看**如何训练一个按偏好生成解的模型**。下面按求解器分组。任务数据集、训练器、别名和检查点接口共用对应算法的公式。

| 想解决的问题 | 方法和入口 |
| --- | --- |
| 如何把多个目标合成一个损失？ | [标量化](scalarization.md) · LS、Tche、mTche、SmoothTche、Soft-mTche、AASF、PNorm、PBI、COSMOS、InvAgg |
| 如何直接优化一个或多个决策？ | [有限解与梯度法](finite.md) · Random、MGDA-UB、Box-MGDA、DominanceRefiner、EPO、PMGDA、PMTL、HVGrad、MOO-SVGD、UMOD、[MosT](finite.md#most)、[SPREAD](finite.md#spread)、FERERO、[FOOPS](finite.md#foops)、PMM、ParetoM³、SURF、POM、STCH-Set |
| 如何让一张网络覆盖前沿？ | [Pareto 集学习](psl.md) · 首页六种训练规则、HV1、HV2、条件分类器、[DOMOO](psl.md#domoo)、[SVH-PSL](psl.md#svh-psl)、PaLoRA、PHN-HVVS、Neural-ES、MOSEL |
| 下层优化后，如何寻找上层 Pareto 解或降低最差任务的损失？ | [Bilevel MOO](bilevel.md) · MOML、[MORBiT](bilevel.md#morbit)、FORUM、WC-MHGD、WC-penalty |
| 如何根据每轮损失更新参数并从训练轨迹中选解？ | [Online MOO](online.md) · OMD-TCH、AdaOMD-TCH |
| 已有固定样本，无法继续查询目标时如何选解？ | [Offline MOO](offline.md) · DOMOO、Offline SPREAD、PCD、ParetoFlow |
| 如何定义 3、5、10 或 15 个目标的测试问题？ | [ManyObjective](../docs/MANY_OBJECTIVE_WORKFLOW.md) · DTLZ1–7、MaF1–15、WFG1–9、[STCH-Set](../docs/MANY_OBJECTIVE_WORKFLOW.md#stch-set) |
| 为什么按方向学习能近似整条前沿？ | [PSL 理论](psl-theory.md) · 极坐标积分、HV1 与 HV2、泛化误差、VLMOP2 解析对照 |
| 如何复查首页第二组实验？ | [复现表 7 和图 4](vlmop2-psl.md) · 训练、读回、计分、作图、自动测试 |
| 如何处理共享参数上的梯度冲突？ | [多任务优化](multitask.md) · MGDA、PCGrad、CAGrad、FairGrad、FAMO、Nash-MTL、SDMGrad |
| 如何用种群搜索非支配解？ | [MOEA/D](black-box.md#moead)、[NSGA-II](black-box.md#nsga-ii)、[SMS-EMOA](black-box.md#sms-emoa) · [实验对比](../results/moea/README.md) |
| 如何在没有解析梯度时选下一次查询？ | [黑盒优化](black-box.md) · ES、MOEA/D-PFL、Sobol、DirHV-EGO、PSL-MOBO、PSL-DirHV-EI、qLogEHVI、qLogNParEGO、[SMOG](black-box.md#smog) |
| 如何用多个奖励学习策略？ | [多目标强化学习](morl.md) · PPO、PG-MORL、CAPQL、MORL/D、GPI-LS |
| 如何解释九列指标？ | [首页指标公式](../README.md#metric-formulas) · 最近距离、平滑距离、Spacing、Sparsity、HV、IP、Cross Angle、PBI、Span |

## 符号与一个贯穿示例

除强化学习外统一按最小化写。决策 $x$ 有 $d$ 个变量，目标向量 $y=F(x)$ 有 $m$ 个分量。若 $F(x')$ 每一项都不大于 $F(x)$，且至少一项严格更小，则 $x'$ 支配 $x$。所有不被其他可行点支配的决策组成 Pareto 集，其目标向量组成 Pareto 前沿。单个优化问题可写为

$$
\min_{x\in X} F(x)=(f_1(x),\ldots,f_m(x)),\qquad
\Delta_m=\lbrace p\in\mathbb R^m:p_i\ge 0,\ \sum_i p_i=1\rbrace.
$$

下文 $p$ 表示输入偏好， $w$ 表示标量化权重， $u=p/\lVert p\rVert_2$ 表示单位射线。 $g_i=\nabla_x f_i$，雅可比 $J$ 的第 $i$ 行是 $g_i^\top$， $G=JJ^\top$。若把系数 $a$ 当作常量，传给优化器的梯度是 $J^\top a$，直接梯度下降沿其负方向走。Adam、投影和回溯会改变实际位移。

对 [VLMOP2](../libmoon/problem/synthetic/vlmop.py) 取 $e=(1,\ldots,1)/\sqrt d$， $X=[-1,1]^d$。任意点都可写成 $x=te+v$，其中 $e^\top v=0$。

$$
f_1=1-\exp(-((t-1)^2+\lVert v\rVert_2^2)),\qquad
f_2=1-\exp(-((t+1)^2+\lVert v\rVert_2^2)).
$$

移去 $v$ 并把 $t$ 截到 $[-1,1]$，两个目标都不会变差。区间内一个目标随 $t$ 增大而下降，另一个上升。因此真实 Pareto 集是 $x=te$ 这条线段，代入上式得到首页红线。训练只调用目标函数，红线用于展示。

**读图时先确认偏好的语义。** 取 $p=(0.2,0.8)$。如果要求 $y$ 位于这条射线上，目标比值应为 $y_1/y_2=1/4$。如果把 $p$ 当作 Tche 的乘法权重，两个加权目标相等时却有 $y_1/y_2=4$。所以预测点贴近前沿且偏好连线交叉可以同时发生。评估时保留原始配对。

## 覆盖范围

[首页实验](../README.md#pareto-solutions-on-vlmop2)展示有限解与条件网络两组 VLMOP2 结果。其余章节按本仓库实现解释相应方法，未给它们补造 VLMOP2 分数。部分方法只提供梯度核心，部分调用可选后端。可执行接口及依赖见[工作流清单](../docs/SUPPORTED_USER_WORKFLOWS.md)。带自定义回调的接口由调用者指定方向，不对应固定目标函数。

原始研究背景见 [LibMOON，NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/03ce71224741e6596059b8680a62978b-Abstract-Datasets_and_Benchmarks_Track.html) 和 [PMGDA](https://arxiv.org/abs/2402.09492)。本手册以各节链接的代码版本为准。
