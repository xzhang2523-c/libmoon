# 有限解与梯度法

[方法目录与记号](README.md) · [通用求解器](../libmoon/solver/gradient/methods/base_solver.py) · [标量化](scalarization.md) · [条件网络](psl.md)

设有 $K$ 个候选决策 $x_k$。上标或下标 $k$ 区分候选， $i$ 区分目标。下文先写单个候选的方向，再讨论同时依赖其他候选的算法。通用求解器默认用 Adam 更新并处理边界。带回溯的求解器另行规定步长。

## Random

[RandomCore](../libmoon/solver/gradient/methods/base_solver.py) 每次为各目标独立采样 $v_i\sim U(0,1)$，再归一化。

$$
a_i=\frac{v_i}{\sum_j v_j},\qquad g=J^\top a.
$$

采样对象是梯度权重。这个规则不追踪某条指定的目标射线，归一化均匀随机数与在单纯形上均匀采样的分布也不同。

## MGDA 与 MGDA-UB

[MGDAUBCore](../libmoon/solver/gradient/methods/core/core_solver.py) 调用[最小范数求解器](../libmoon/solver/gradient/methods/core/mgda_core.py)。寻找梯度凸包里离原点最近的点。

$$
a^{\ast}=\arg\min_{a\in\Delta_m} a^\top G a,\qquad d=-J^\top a^{\ast}.
$$

双目标时令 $v=g_1-g_2$。若 $v\ne 0$，第一项系数是

$$
a_1^{\ast}=\min(1,\max(0,-g_2^\top v/\lVert v\rVert_2^2)),\qquad a_2^{\ast}=1-a_1^{\ast}.
$$

若两个梯度相同，所有凸组合给出同一方向。合成问题的 MGDA 使用完整决策雅可比，旧名 MGDAUBSolver 仍可用，网络的共享参数或共享表示会产生不同的 Gram 矩阵。无约束下得到零方向只说明一阶 Pareto 驻点条件成立。

## Box-MGDA

[BoxMGDASolver](../libmoon/solver/gradient/methods/box_mgda_solver.py) 把可行域直接写进双目标子问题。令上下界为 $l,u$。

$$
\min_{l-x\le d\le u-x}\left(\max_i g_i^\top d+\frac12\lVert d\rVert_2^2\right).
$$

固定对偶权重后，把 $-J^\top a$ 截到可行位移区间。再通过一维权重搜索和逐目标 Armijo 检验确定可接受的更新。即使某个梯度指向边界外，也能搜索沿边界的下降方向。

## DominanceRefiner

[支配改进](../libmoon/solver/gradient/methods/dominance_refiner.py) 对双目标分别尝试改善一个目标，并限制另一个目标的一阶变化。

$$
\min_d g_i^\top d+\frac12\lVert d\rVert_2^2,\qquad
g_j^\top d\le0,\quad l-x\le d\le u-x,\quad j\ne i.
$$

线性模型只用于提议方向。真正接受之前需要重新计算目标值，检查候选是否改善原点的目标向量。

## EPO

[EPOCore](../libmoon/solver/gradient/methods/epo_solver.py) 把严格正的射线偏好转换为倒数权重。设 $r_i=1/p_i$， $v_i=r_i y_i$， $q_i=v_i/\sum_j v_j$，且 $y_i\gt 0$。

$$
\mu=\sum_i q_i\log(mq_i),\qquad
b_i=r_i(\log(mq_i)-\mu),\qquad c=Gb.
$$

若 $y$ 与 $p$ 成比例， $q$ 为均匀分布， $\mu=0$。两阶段都在单纯形上求 $a$，返回 $J^\top a$ 作为梯度。

1. **平衡步**。当 $\mu\gt 10^{-4}$，最大化 $c^\top a$。若所有 $c_i\le0$，要求 $Ga\ge0$。否则，对最大 $v_i$ 对应的行要求 $(Ga)_i\ge0$，其余 $c_i\le0$ 的行要求 $(Ga)_i\ge c_i$，剩余行不加限制。
2. **下降步**。其余情况用默认非松弛问题，最大化 $\mathbf{1}^\top Ga$，满足 $Ga\ge0$ 和 $c^\top a\ge\min(0,\max_i c_i)$。

双目标只剩 $a=(t,1-t)$。每条不等式给 $t$ 加一个边界，线性目标在可行区间端点可取到最优值。这是 [PSL 批量计算](../scripts/vlmop2_psl/directions.py)的依据。

## PMGDA

[PMGDA 论文](https://arxiv.org/abs/2402.09492)给出偏好约束下的预测与校正框架。本节按 [PMGDACore](../libmoon/solver/gradient/methods/pmgda_solver.py) 的射线距离和[默认参数](../libmoon/config/pmgda.json)写。令 $u=p/\lVert p\rVert_2$。

$$
h(y)=\lVert y-(u^\top y)u\rVert_2,\qquad c=\nabla_y h,\qquad g_h=J^\top c.
$$

**预测步**。当 $h\le0.01$，投影到约束切空间，再在投影梯度的凸包里找最小范数组合。若 $g_h=0$，取 $P=I$。

$$
P=I-\frac{g_hg_h^\top}{g_h^\top g_h},\qquad
a^{\ast}=\arg\min_{a\in\Delta_m}\lVert PJ^\top a\rVert_2^2,\qquad d=-PJ^\top a^{\ast}.
$$

若 $g_h\ne0$，返回给原始雅可比的系数是 $a^{\ast}-c(g_h^\top J^\top a^{\ast})/\lVert g_h\rVert_2^2$。投影后不能直接把原凸组合系数乘回未投影的雅可比。

**校正步**。当 $h\gt 0.01$，将各目标梯度和约束梯度按行单位化，组成矩阵 $U$，零目标梯度保留为零。用 $v=U^\top b$ 求线性规划。

$$
\max_{b\in\Delta_{m+1}, t}t,\qquad
g_i^\top v\ge t\quad(\forall i),\qquad g_h^\top v\ge0.95\lVert g_h\rVert_2.
$$

沿 $-v$ 走能一阶降低偏差。若此时约束梯度为零，当前实现报告无法校正。双目标有三个候选单位梯度，PSL 代码枚举三角形被约束及两目标等值线切分后的顶点。

**实际更新**。[有限解的回溯](../libmoon/solver/gradient/methods/preference_step.py)以投影后的真实位移 $\delta$ 检验试探点。校正要求偏差严格下降并通过 Armijo 检验，预测要求留在容差带内并按目标逐项检验。PSL 则把系数用于同一网络的反向传播，不能把单点的接受条件直接套到网络更新上。

## PMTL

[PMTLCore](../libmoon/solver/gradient/methods/pmtl_solver.py) 用单位偏好 $u_k$ 划分目标空间。对第 $k$ 个候选定义

$$
v_{jk}=u_j-u_k,\qquad A_k=\lbrace j:v_{jk}^\top y_k\gt 0\rbrace.
$$

第一阶段只对被违反的约束梯度 $J_k^\top v_{jk}$ 做最小范数组合。全部候选都进入分区后，第二阶段把目标梯度也放进同一凸包。分区只约束相对方向，允许扇区内存在多个解。

## HVGrad

[GradHVCore](../libmoon/solver/gradient/methods/gradhv_solver.py) 对每个非支配层分别计算超体积梯度。双目标单层按第一目标 $x_i$ 递增排序，第二目标记作 $v_i$，令 $x_{K+1}=r_1$， $v_0=r_2$。对无重合的前沿内部排序区域，

$$
HV=\sum_{i=1}^K(x_{i+1}-x_i)(r_2-v_i),\qquad
-\nabla_{(x_i,v_i)}HV=(v_{i-1}-v_i,\ x_{i+1}-x_i).
$$

用负的 HV 梯度作为最小化权重，默认在目标空间逐点归一化。实现还处理重复点和动态参考点。动态参考点用于求方向，报告分数时各方法使用同一个固定参考点。

## MOO-SVGD

[MOO-SVGD](../libmoon/solver/gradient/methods/moosvgd_solver.py) 先求每个粒子的 MGDA 梯度 $b_j$。令 $D_{ij}=\lVert y_i-y_j\rVert_2^2$。默认 legacy 核保留以下乘法顺序，带宽 $\lambda=5\times10^{-6}$。

$$
h=\frac{\mathrm{median}(D)}{\log K},\qquad
K_{ij}=\exp(-D_{ij}h/\lambda).
$$

中位数对完整距离矩阵取值并停止求导。fixed 模式去掉因子 $h$。传给下降优化器的梯度是

$$
g_i^{\mathrm{out}}=\frac1K\left(\sum_j K_{ij}b_j+
\frac12 J_i^\top\nabla_{y_i}\sum_{a,b}K_{ab}\right).
$$

第一项在粒子间传递方向，第二项在下降时推动相近粒子分离。对称核求和计算了两次配对，因此乘二分之一。单粒子的排斥项为零。

## UMOD

[UMODSolver](../libmoon/solver/gradient/methods/umod_solver.py) 用 mTche 求解，并在[更新偏好](../libmoon/solver/gradient/methods/base_solver.py)时拟合角度到目标的代理模型 $H_\psi$。

$$
\min_\psi\sum_k\lVert H_\psi(\theta_k)-y_k\rVert_2^2,\qquad
\max_{\theta_1,\ldots,\theta_K}\min_{i\ne j}\lVert H_\psi(\theta_i)-H_\psi(\theta_j)\rVert_2.
$$

第二步固定代理模型，调整偏好角度以拉开最近的两个预测点。角度限制在第一象限内部以避免 mTche 除零。

## 自定义梯度

[GradientCallbackSolver](../libmoon/solver/gradient/methods/callback_solver.py) 允许调用者提供梯度规则。写成 $g=\mathcal C(x,F(x),J,\ldots)$ 时， $\mathcal C$ 的具体数学目标由回调定义。它不自动具备 MGDA 的最小范数性质或 PMGDA 的偏好约束。

## MosT

[论文](https://arxiv.org/abs/2403.04099) · [作者仓库](https://github.com/tianyi-lab/MosT) · [实现](../libmoon/solver/gradient/methods/most_solver.py) · [示例](../examples/most.py)

MosT 让 $K$ 个解分担 $m$ 个最小化目标。定义代价 $C_{ij}=f_i(x_j)$，每行对应一个目标，每列对应一个解。均匀边缘约束使每个目标送出相同的质量，每个解收到相同的质量。

$$
\min_{\Gamma\geq 0}\ \sum_{i,j} C_{ij}\Gamma_{ij}
-\tau\sum_i\max_j\Gamma_{ij},
\qquad \Gamma\mathbf{1}_K=\frac{\mathbf{1}_m}{m},
\quad \Gamma^\top\mathbf{1}_m=\frac{\mathbf{1}_K}{K}.
$$

当 $\tau=0$ 时求解线性最优传输。正则项鼓励每个目标把质量集中给更少的解。对 $\tau>0$，实现固定各行的最大项，反复求解线性子问题，得到局部改进。若 $m$ 是 $K$ 的倍数，线性分配已能把每行的全部质量交给一个解。

对第 $j$ 个解，取 $I_j=\{i:\Gamma_{ij}>0\}$。只对分配到的目标求最小范数凸组合，避免未分配的零向量导致方向恒为零。

$$
g_j=\sum_{i\in I_j}\lambda_i^\star\Gamma_{ij}\nabla f_i(x_j),
\qquad
\lambda^\star\in\arg\min_{\lambda\in\Delta_{|I_j|}}
\left\|\sum_{i\in I_j}\lambda_i\Gamma_{ij}\nabla f_i(x_j)\right\|_2^2 .
$$

LibMOON+ 每轮按 $g_j$ 做一次 Adam 更新并投影到边界内。这里的平衡约束作用于分配质量，不保证返回点沿前沿等距。

**MosT-E** 用于 $m<K$。保留原始目标，再固定采样 $w_s\sim\mathrm{Dirichlet}(\mathbf{1}_m)$，加入 $\tilde f_s(x)=\sum_i w_{si} f_i(x)$，对扩展后的代价和梯度执行同一算法。默认将目标总数扩到 $4K$，传入 `n_aux=0` 可以关闭扩展。最终报告原始 $m$ 个目标。

## SPREAD

[ICLR 2026 论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/bb74d3d956cc960f693716b3595593d7-Abstract-Conference.html) · [作者代码](https://github.com/upb-sciml/moo-spread) · [实现](../libmoon/solver/gradient/methods/spread_solver.py) · [VLMOP2 示例](../examples/spread.py) · [离线版本](offline.md)

SPREAD 用扩散模型生成候选解，再利用目标梯度共同下降，并用目标空间中的排斥项鼓励解分散。初始矩阵每行对应一个决策，行数决定保留的解数，无需预先给每个解分配偏好。

训练时，从盒约束内的设计样本 $x_0$ 构造带噪决策 $x_t$，用略微放宽的目标 $F(x_0)+\epsilon\mathbf 1$ 作为条件。条件去噪网络预测加入的标准高斯噪声 $\xi$。

$$
x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\xi,\qquad
\mathcal L=\mathbb E\left\|\xi-\xi_\theta(x_t,t,F(x_0)+\epsilon\mathbf 1)\right\|_2^2.
$$

逆扩散时，输入条件换成当前目标值。对一次去噪后得到的第 $i$ 个决策 $x_i$，取雅可比矩阵 $J_i$，求梯度凸包中最短的向量 $g_i$。以 $-g_i$ 为搜索方向，用 Armijo 回溯分别确定步长 $\eta_i$。

$$
w_i\in\arg\min_{w\in\Delta_m}\|J_i^\top w\|_2^2,\qquad
g_i=J_i^\top w_i.
$$

令 $u_i=\Pi_X(x_i-\eta_i(h_i+\gamma_i\delta))$，其中 $\delta$ 是共用的随机单位向量。实现以有限步梯度下降近似求解以下方向子问题。

$$
\min_{h_1,\ldots,h_N}
-\frac{1}{N}\sum_i g_i^\top h_i+
\frac{2\lambda}{N(N-1)}
\sum_{i<j}\exp\left(-\frac{\|F(u_i)-F(u_j)\|_2^2}{\sigma^2}\right).
$$

默认使用两层、宽度 32 的条件网络，256 个拉丁超立方样本，256 次去噪训练更新和每步 4 次方向更新。实现限制随机扰动的幅度，按非支配等级合并历史解和新解，最后一层用拥挤距离截断。固定大小的返回集可能包含受支配解，取 `result["y"][result["nondominated_indices"]]` 可得到其中的非支配目标向量。`point_evaluations` 同时计入训练、回溯、排斥项和存档评估。

## FERERO

[Chen 等，NeurIPS 2024](https://arxiv.org/abs/2412.01773) · [示例](../examples/ferero.py)

记 $J$ 为 $F$ 的雅可比，$s=AF$ 为非负的相对偏好得分。`FEREROSolver` 对每个起点求解论文算法 1 的确定性子问题。

$$
\min_{d,c}\ c+\tfrac12\|d\|_2^2
\quad\mathrm{s.t.}\quad
AJd\le c\,s/\|s\|_1,\quad
B_gJd\le -c_g(B_gF-b_g),\quad B_hJd=-c_h(B_hF-b_h).
$$

`inequalities=(B_g,b_g)` 和 `equalities=(B_h,b_h)` 表示绝对目标约束。传入 `prefs` 时增加垂直于偏好射线的等式。步长为 $\eta$ 时，再限制 $x+\eta d$ 位于问题的决策域内。约束在当前点线性化，最终应复查真实残差。子问题不可行时抛出异常。

## FOOPS

[Chen 等，ICML 2025](https://proceedings.mlr.press/v267/chen25bw.html) · [独立实现](../libmoon/solver/gradient/methods/foops_solver.py) · [示例](../examples/foops.py)

FOOPS 在弱 Pareto 最优的约束下最小化给定的标量偏好损失 $f_0(x)$。每个起点直接优化一个决策，换偏好时需要重新求解，因此归入偏好引导的有限解优化。PSL 则训练可以为新偏好预测解的条件模型。

LibMOON 根据论文算法 1 独立实现了内外层均使用投影梯度下降的确定性版本。用 $z$ 表示论文的辅助变量 $y$，与返回值中的目标矩阵区分。固定 $x$，从上轮的 $z$ 开始，对下式执行 `inner_steps` 步梯度下降，每步投影到决策域。

$$
h(x,z)=\tau\log\sum_{i=1}^m\exp\left(\frac{f_i(z)-f_i(x)}{\tau}\right)
+\frac{\ell}{2}\lVert x-z\rVert^2 .
$$

然后固定更新后的 $z$，令 $v=\tau\log m-h(x,z)$，用一步投影梯度下降更新 $x$。

$$
x^+=\Pi_X\left(x-\alpha\nabla_x\left[f_0(x)+\gamma_t |v|^\theta\right]\right).
$$

内层只近似求解，$v$ 可能为负。外层保留绝对值，不对内层迭代反向传播。`alpha`、`beta` 分别为外层和内层步长，`gamma` 可以是正常数或接受从零开始的迭代编号的函数。`aux_init` 默认取初始决策。`y_history` 记录每次更新前的目标值，`gap_history` 记录同一轮的 $v$。有限步惩罚法不保证最终解精确满足弱 Pareto 最优性。

示例对 VLMOP1 的每个目标方向 $r=(a,b)$ 独立求解，取 $f_0(x)=(b f_1(x)-a f_2(x))^2/(a^2+b^2)$。在目标值非负时，这就是目标向量到偏好射线的距离平方。输出的目标占比可与给定方向直接比较。

## PMM

[Roy 等，NeurIPS 2025](https://openreview.net/forum?id=4qE0rnS93Z) · [示例](../examples/preference.py)

给定额外的决策偏好损失 $f_0(x)$，令 $H=\nabla^2(w^\top F)$。`PMMSolver` 通过隐式求导更新权重，再对新的加权和执行若干步梯度下降。

$$
H^\top v=\nabla f_0(x),\qquad
w^+=\Pi_\Delta(w+\eta_w J v),\qquad
x^+=\Pi_X(x-\eta_x J^\top w^+).
$$

此处使用无约束内层最优点的导数。若箱约束在最优点处活跃，裁剪后的更新只是近似。默认要求加权 Hessian 可逆，`damping` 可显式加入对角正则项。

## ParetoM³

[Tang 和 Lu，NeurIPS 2026](https://arxiv.org/abs/2611.18252) · [示例](../examples/preference.py)

`ParetoM3Solver` 使用辅助决策 $z$、单纯形权重 $w$ 和三个移动中心。两个决策共享当前权重，权重更新使用两个新决策的目标值。

$$
\begin{aligned}
x^+&=\Pi_X(x-\alpha[\nabla f_0(x)+p_x(x-\bar x)+\rho J(x)^\top w]),\\
z^+&=\Pi_X(z-\beta[J(z)^\top w+p_y(z-\bar z)]),\\
w^+&=\Pi_\Delta(\bar w+[F(z^+)-F(x^+)]/p_\lambda).
\end{aligned}
$$

三个中心分别按 $\bar u^+=(1-\omega)\bar u+\omega u^+$ 更新。实现采用相同的平滑速率，初始 $z=x$。与 PMM 一样，每个起点独立寻找指定偏好下的解。

## SURF

[Jiang 等，NeurIPS 2026](https://arxiv.org/abs/2605.20619) · [示例](../examples/surf.py)

`SURFSolver` 按双目标标量化权重 $w_i$ 的顺序连接相邻解，以折线弧长估计累计分布。

$$
C(w_i)=\frac{\sum_{j<i}\|F(x_{j+1})-F(x_j)\|_2}
{\sum_{j<K}\|F(x_{j+1})-F(x_j)\|_2},
\qquad C_{t+1}=(1-\alpha)C_t+\alpha C.
$$

用保形分段三次插值补齐网格，下一轮取等间隔分位数的逆像，并用上一轮的解初始化。所有解重合时保留原分布。默认使用线性加权，`agg_name="Tche"` 使用零理想点的切比雪夫标量化。

## POM

[Li 等，ICML 2026](https://proceedings.mlr.press/v306/li26iu.html) · [示例](../examples/pom.py)

`select_pom` 使用有限候选池上的蒙特卡洛估计。给定 $S$ 组联合后验样本，$\hat p_i$ 为候选 $i$ 在池与已有观测的并集中不被支配的频率。对大小为 $q$ 的批次 $B$，用论文式 8 的独立性近似组合质量与覆盖。

$$
\widehat{\mathrm{POM}}(B)=
\left(\prod_{i\in B}\hat p_i\right)\frac1S\sum_{s=1}^S C_s(B).
$$

默认的 $C_s$ 是被批次弱支配的候选占比。传入 `reference` 后改用相对已有观测的超体积增量。函数只返回候选下标。小池枚举批次，较大池可设 `greedy=True`。

对独立高斯预测，`pom_gaussian_samples` 按已有非支配目标的坐标切分区间。每个区间按高斯概率质量采样，用截断正态均值代表落点，保留受支配区域的概率。若各预测相关，直接传入联合后验样本。代理模型由调用者提供。

## STCH-Set

[Lin 等，ICLR 2025](https://arxiv.org/abs/2405.19650) · [多目标测试题](../docs/MANY_OBJECTIVE_WORKFLOW.md#stch-set) · [示例](../examples/stch_set.py)

用 $K$ 个决策共同覆盖 $m$ 个目标。`stch_set_loss` 采用作者二次问题实验中的等权、同温度形式，$Y_{ij}=f_j(x_i)$。

$$
b_j=-\mu\log\sum_{i=1}^K e^{-Y_{ij}/\mu},
\qquad L=\mu\log\sum_{j=1}^m e^{b_j/\mu}.
$$

温度趋近于零时，该损失趋于 $\max_j\min_i Y_{ij}$。所有决策通过同一个标量损失更新。
