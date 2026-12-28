# Bilevel MOO

[方法目录](README.md) · [求解器](../libmoon/solver/bilevel/solvers.py) · [可运行示例](../examples/bilevel.py) · [数值测试](../tests/test_bilevel.py)

上层选择 $x$，下层给出响应 $y$。四个方法都最小化向量 $F$，下层损失 $g$ 是标量。

$$
\min_{x,y}\ F(x,y)=(F_1(x,y),\dots,F_m(x,y)),\qquad
y\in\arg\min_w g(x,w).
$$

| 方法 | 每次调用的输出 | 下层处理 |
| --- | --- | --- |
| [MOML](#moml) | 一个候选解 | 对有限步梯度下降反向传播 |
| [FORUM](#forum) | 一个候选解 | 用一阶梯度估计下层最优值差距 |
| [WC-MHGD](#wc-mhgd) | 每组偏好一个候选解 | 强凸下层，隐式超梯度 |
| [WC-penalty](#wc-penalty) | 每组偏好一个候选解 | 凸下层，惩罚一阶驻点残差 |

调用时传入 `lower(x, y)` 和 `upper(x, y)`。输入是同一设备、同一浮点类型的一维 PyTorch 张量。下层返回零维张量，上层返回长度 $m\ge2$ 的一维张量。求解器不修改初值。这里考虑无约束的实变量，下层若有边界或其他约束，单独检查 $\nabla_y g=0$ 通常不够。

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

安装当前工作树后运行 `python -I examples/bilevel.py`。示例中前三个方法使用 $g=(y-x)^2/2$。WC-penalty 使用论文附录 G (iii) 的非强凸下层

$$
g=\tfrac12(y_1-x)^2+\tfrac12(y_2-x)^2+\tfrac14y_3^4,\qquad
F_i=(y_1-i)^2+(y_2-x)^2+y_3^2,\quad i=1,2.
$$

两个算例的下层最优响应分别为 $y=x$ 和 $y=(x,x,0)$。对应的上层 Pareto 集是 $1\le x\le2$，PF 为 $((x-1)^2,(x-2)^2)$。当 $z^*=0$ 时，解析解为

$$
x^*(r)=\frac{\sqrt{r_1}+2\sqrt{r_2}}{\sqrt{r_1}+\sqrt{r_2}}.
$$

用 `python -m pytest -q tests/test_bilevel.py` 检查超梯度、约束校正、投影、偏好顺序和随机采样。
