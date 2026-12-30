# Bilevel MOO

[方法目录](README.md) · [求解器](../libmoon/solver/bilevel/solvers.py) · [可运行示例](../examples/bilevel.py) · [数值测试](../tests/test_bilevel.py)

上层选择 $x$，下层给出响应 $y$。五个方法共用向量上层损失 $F$ 和标量下层损失 $g$。MORBiT 在给定的目标尺度上最小化最大损失，其他方法寻找 Pareto 候选解。

$$
\min_{x,y}\ F(x,y)=(F_1(x,y),\dots,F_m(x,y)),\qquad
y\in\arg\min_w g(x,w).
$$

| 方法 | 每次调用的输出 | 下层处理 |
| --- | --- | --- |
| [MOML](#moml) | 一个候选解 | 对有限步梯度下降反向传播 |
| [MORBiT](#morbit) | 一个最小化最坏任务损失的候选解 | 每轮一步下层下降，隐式超梯度与任务权重投影上升 |
| [FORUM](#forum) | 一个候选解 | 用一阶梯度估计下层最优值差距 |
| [WC-MHGD](#wc-mhgd) | 每组偏好一个候选解 | 强凸下层，隐式超梯度 |
| [WC-penalty](#wc-penalty) | 每组偏好一个候选解 | 凸下层，惩罚一阶驻点残差 |

调用时传入 `lower(x, y)` 和 `upper(x, y)`。输入是同一设备、同一浮点类型的一维 PyTorch 张量。下层返回零维张量，上层返回长度 $m\ge2$ 的一维张量。求解器不修改初值。下层变量无约束。下层若有边界或其他约束，单独检查 $\nabla_y g=0$ 通常不够。

## MOML

[Ye 等，NeurIPS 2021，算法 1](https://proceedings.neurips.cc/paper_files/paper/2021/hash/b23975176653284f1f7356ba5539cfcb-Abstract.html) · [AIJ 2024 扩展版](https://baijiong-lin.github.io/files/aij2024.pdf) · [作者代码](https://github.com/Baijiong-Lin/MOML)

`MOMLSolver(lower, upper).solve(x, y)` 每轮从给定的 $y_0$ 出发，展开 `inner_steps` 步。令 $h_i$ 表示对 $x$ 的全导数，其中包含通过下层更新传递的梯度。

$$
\begin{aligned}
y_{t+1}&=y_t-\alpha\nabla_y g(x,y_t),\\
h_i&=\frac{d}{dx} F_i(x,y_K(x)),\\
w&\in\arg\min_{w\in\Delta}\left\|\sum_iw_i h_i\right\|_2^2,\qquad
x^+=x-\beta\sum_i w_i h_i.
\end{aligned}
$$

$\Delta$ 为概率单纯形。这里使用 MGDA，$\alpha$ 对应 `inner_lr`，$\beta$ 对应 `step_size`。最后一次上层更新之后重新计算下层响应。展开步数增加会增大反向传播的内存开销。

## MORBiT

[Gu 等，ICLR 2023，算法 1 和式 (7)–(8)](https://openreview.net/forum?id=PvDY71zKsvP) · [作者代码](https://github.com/minimario/MORBiT) · [三任务示例](../examples/morbit.py) · [数值测试](../tests/test_morbit.py)

各任务共享决策 $x$，各自有下层响应 $y_i$。MORBiT 让损失较大的任务获得更高权重，求一个鲁棒解。任务的损失尺度会影响解，使用前应确认各项可以直接比较。

$$
\min_{x\in X}\max_{1\le i\le m} F_i(x,y_i^*(x)),\qquad
y_i^*(x)=\arg\min_{z_i}g_i(x,z_i).
$$

令 `y` 为所有 $y_i$ 拼接的一维向量，`lower` 返回 $\sum_i g_i(x,y_i)$，`upper` 按相同顺序返回各任务损失。各任务下层维数可以不同。对每个 $y_i$，要求 $g_i$ 二阶可微且强凸。这样下层 Hessian 为分块对角矩阵。已有的共享下层模型也可以直接传入。

`MORBiTSolver(lower, upper).solve(x, y)` 从均匀权重 $\lambda$ 出发。每轮先做一步下层下降，再在 $(x,y^+)$ 处用更新前的 $\lambda$ 计算加权损失 $L=\lambda^\top F$ 和隐式超梯度。利用线性性，每轮只需解一个线性系统。

$$
\begin{aligned}
y^+ &= y-\beta\nabla_y g(x,y),\\
\nabla^2_{yy}g\,v &= \nabla_y L,\qquad h=\nabla_x L-\nabla^2_{xy}g\,v,\\
x^+ &= \Pi_X(x-\alpha h),\\
\lambda^+ &= \Pi_{\Delta_m}(\lambda+\gamma F(x,y^+)).
\end{aligned}
$$

`step_size`、`inner_lr`、`dual_lr` 分别对应 $\alpha,\beta,\gamma$。有上层约束时从可行初值出发，传入欧氏投影 `project_x`。默认上层无约束。`mode="cg"` 用共轭梯度求解，`linear_steps` 限制迭代次数。小批量训练时用 `mode="neumann"`，同时提供每次独立采样的 `sample_lower` 和 `sample_upper`。截断阶数和步长由 `linear_steps` 和 `eta` 控制，需保证级数收敛。

默认 `output="last"` 返回最后的 `x`、`y`、`weights`，不追加下层迭代。`output="random"` 按论文从 $1,\dots,K$ 均匀抽取 $\tau$，返回 $(x^\tau,y^{\tau-1},\lambda^\tau)$，约定 $y^0=y^1$ 为给定初值。可在 `solve` 中传入 `generator` 固定抽样。`objectives` 和 `worst_loss` 用完整损失在返回点计算。`residual` 给出下层梯度范数，残差大时还需检查下层响应。

安装当前源码后运行 `python -I examples/morbit.py`。示例的精确下层响应为 $(x,2x,-x)$，此时三个损失为 $x^2,(2x-3)^2,(x-1/2)^2$。平均损失在 $x=13/12$ 最小，此时最大损失为 $169/144$。鲁棒解为 $x=1$，此时前两个损失均为 1，第三个为 $1/4$。对应的最优权重为 $(2/3,1/3,0)$。

## FORUM

[Ye 等，ECAI 2024，算法 1 和式 (9)–(12)](https://arxiv.org/abs/2401.09257) · [作者代码](https://github.com/Baijiong-Lin/FORUM)

`FORUMSolver(lower, upper).solve(x, y)` 从当前 $y$ 做若干步下层下降得到 $\hat y$，计算值差时停止对 $\hat y$ 的反向传播。令 $z=(x,y)$，$a_i=\nabla_z F_i$。

$$
\begin{aligned}
b&=\nabla_z g(x,y)-(\nabla_x g(x,\hat y),0),\qquad
\phi=\tfrac{\rho}{2}\|b\|^2,\\
\pi_i&=(2\phi-b^\top a_i)/\|b\|^2,\\
(w,\gamma)&\in\arg\min_{\substack{w\in\Delta,\ \gamma\ge0\\\gamma\ge w^\top\pi}}
\tfrac12\left\|\sum_i w_i a_i+\gamma b\right\|^2-\gamma\phi .
\end{aligned}
$$

初始权重均匀。设 $\bar w\leftarrow(1-\beta_k)\bar w+\beta_k w$，默认 $\beta_k=1/\sqrt{k+1}$，也可用 `beta` 指定常数。联合更新

$$
z^+=z-\mu\left(\sum_i\bar w_i a_i+\max(0,\bar w^\top\pi)b\right).
$$

当 $b=0$ 时，退化为对联合变量使用 MGDA，省去校正项。算法只需一阶导数。

## WC-MHGD

[Zhang 等，AAAI 2026，算法 1–3](https://arxiv.org/abs/2511.07824) · [正式论文](https://doi.org/10.1609/AAAI.V40I34.40097)

`WCMHGDSolver(lower, upper).solve(x, y, prefs)` 假定 $g(x,\cdot)$ 强凸。继承上一轮的下层变量，继续做 `inner_steps` 步梯度下降。对每个目标，默认用共轭梯度法近似求解下式，保留上一轮的 $v_i$ 作为初值。

$$
\nabla_{yy}^2 g\,v_i=\nabla_y F_i,\qquad
h_i=\nabla_x F_i-\nabla_{xy}^2 g\,v_i .
$$

给定正偏好 $r$，记 $d_i=r_i h_i$，$b_i=r_i(F_i-z_i^*)$。权重由论文式 (5) 的二次规划确定。

$$
w\in\arg\min_{w\in\Delta}
\left\|\sum_i w_i d_i\right\|^2-u\,w^\top b,\qquad
x^+=x-\beta\sum_iw_i d_i.
$$

`mode="cg"` 使用确定性共轭梯度。`mode="neumann"` 在当前下层位置用截断 Neumann 级数近似逆 Hessian 乘积。`linear_steps` 控制迭代次数。随机模式下，每步以独立的小批量计算 Hessian 向量积，令 $s_0=\nabla_y F_i$，$s_j=(I-\eta H_j)s_{j-1}$，取 $v_i=\eta\sum_{j=0}^Q s_j$。选择 `eta` 时应保证级数收敛。求解器使用向量积，无需显式构建完整 Hessian。

## WC-penalty

[Zhang 等，ICML 2026](https://proceedings.mlr.press/v306/zhang26er.html) · [算法、假设和附录 G](https://arxiv.org/html/2605.09094v1)

`WCPenaltySolver(lower, upper).solve(x, y, prefs)` 用等式 $h=\nabla_y g(x,y)=0$ 表达无约束、可微凸下层的最优性。下层可以有多个最优解。若下层非凸，驻点可能是鞍点或局部极大点。论文的收敛保证还需要相应的正则条件。

$$
\begin{aligned}
e_i&=r_i(F_i(x,y)-z_i^*)+\delta_i-\rho,\\
P&=\rho+\tfrac u2\|h\|^2+\tfrac v2\sum_i e_i^2,\\
(x,y,\rho)^+&=(x,y,\rho)-\eta\nabla_{x,y,\rho}P,\qquad
\delta^+=[\delta-\eta v e]_+ .
\end{aligned}
$$

`u` 控制下层驻点罚项，`v` 控制加权目标约束。每步使用同一组更新前的变量，仅将松弛变量 `slack` 投影到非负区域。求导需要下层二阶向量积。当罚系数增大时，通常需要减小步长。有限罚系数会带来偏差，可用输出的 `rho` 和 `slack` 复算 $e$。

## Preference sweep

```python
import torch
from libmoon.solver.bilevel import WCMHGDSolver

def lower(x, y):
    return 0.5 * (y - x).square().sum()

def upper(x, y):
    return torch.stack(((y - 1).square().sum(), (y - 2).square().sum()))

x = torch.tensor([1.5], dtype=torch.float64)
prefs = [[0.1, 0.9], [0.5, 0.5], [0.9, 0.1]]
solver = WCMHGDSolver(lower, upper, inner_steps=1, inner_lr=1., step_size=0.2, u=4.)
out = solver.solve(x, torch.zeros_like(x), prefs)
print(out["x"], out["objectives"], out["residual"])
```

两种 WC 方法都按输入顺序从相同初值独立求解，把每行正偏好归一化到和为 1。可选 `ideal` 是逐目标参考下界 $z^*$，默认为零。`objectives` 保留未平移的目标值。`x` 和 `y` 分别是上层与下层变量，`residual` 是 $\|\nabla_y g\|_2$。获得候选点后，先检查下层残差，再做非支配筛选。仅改变偏好不能保证覆盖整条 PF。

随机训练时，给 WC-MHGD 的 `mode="neumann"` 或 WC-penalty 同时传入 `sample_lower` 和 `sample_upper`。这两个回调与原函数同签名，每次调用应自行采样，批量大小与随机种子由调用方控制。最终评估使用原始 `lower` 和 `upper`。

安装当前工作树后运行 `python -I examples/bilevel.py`。示例中前四个方法使用 $g=(y-x)^2/2$。WC-penalty 使用论文附录 G (iii) 的非强凸下层

$$
g=\tfrac12(y_1-x)^2+\tfrac12(y_2-x)^2+\tfrac14y_3^4,\qquad
F_i=(y_1-i)^2+(y_2-x)^2+y_3^2,\quad i=1,2.
$$

两个算例的下层最优响应分别为 $y=x$ 和 $y=(x,x,0)$。对应的上层 Pareto 集是 $1\le x\le2$，PF 为 $((x-1)^2,(x-2)^2)$。当 $z^*=0$ 时，解析解为

$$
x^*(r)=\frac{\sqrt{r_1}+2\sqrt{r_2}}{\sqrt{r_1}+\sqrt{r_2}}.
$$

用 `python -m pytest -q tests/test_bilevel.py tests/test_morbit.py` 检查超梯度、约束校正、投影、鲁棒解、偏好顺序和随机采样。
