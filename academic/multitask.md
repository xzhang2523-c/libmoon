# 多任务学习中的共享梯度

[方法目录](README.md) · [自定义训练循环](../docs/CUSTOM_NEURAL_WORKFLOW.md)

令 $g_i$ 是第 $i$ 个任务损失对共享参数的梯度， $J$ 按行堆叠这些梯度， $G=JJ^\top$， $\bar g=\sum_i g_i/m$。下面给出送给下降优化器的共享梯度。任务专属参数、裁剪、动量和调度按各训练器处理。比较不同方法时必须同时考虑梯度尺度。

## MGDA

[共享梯度组合](../libmoon/solver/gradient/methods/core/mgda_core.py) 对任务梯度求最小范数凸组合。

$$
a^{\ast}=\arg\min_{a\in\Delta_m}a^\top G a,\qquad g=J^\top a^{\ast}.
$$

这与[有限解的 MGDA](finite.md)使用相同子问题。这里每个任务都依赖同一共享网络，梯度所在的参数空间随选取的层而改变。

## PCGrad

[PCGradCore](../libmoon/solver/gradient/methods/core/pcgrad_core.py) 从 $v_i=g_i$ 开始，按随机次序遍历其余任务 $j$。若 $g_j$ 非零，执行

$$
v_i\leftarrow v_i-\frac{\min(0,v_i^\top g_j)}{\lVert g_j\rVert_2^2}g_j,\qquad
g=\sum_i v_i.
$$

目标方向始终用原来的 $g_j$。一次投影只消去当前冲突，后续投影可能改变之前的内积，因此多任务时顺序有影响。

## CAGrad

[CAGradCore](../libmoon/solver/gradient/methods/core/cagrad_core.py) 在平均方向周围寻找兼顾任务的修正。令 $u=\mathbf1/m$， $c=\alpha\sqrt{u^\top Gu+\epsilon}+\epsilon$， $\epsilon=10^{-8}$。

$$
a^{\ast}=\arg\min_{a\in\Delta_m}\left(a^\top Gu+c\sqrt{a^\top Ga+\epsilon}\right),
\qquad v=J^\top a^{\ast}.
$$

$$
g=\frac{m}{s}\left(\bar g+\frac{c}{\lVert v\rVert_2+\epsilon}v\right).
$$

rescale 为 0、1、2 时， $s$ 分别是 $1$、 $1+\alpha^2$、 $1+\alpha$。代码使用 SLSQP 求第一步。

## FairGrad

[FairGradCore](../libmoon/solver/gradient/methods/core/fairgrad_core.py) 用非负约束最小二乘求解任务收益与权重的平衡关系。

$$
\min_{a\gt 0}\sum_i\left((Ga)_i-a_i^{-1/\alpha}\right)^2,\qquad
g=mJ^\top a.
$$

$(Ga)_i$ 为任务 $i$ 梯度与合成方向的内积。实现保留未经单纯形归一化的系数，并记录方程残差，不能仅凭求解结束就认定残差为零。

## FAMO

[FAMOCore](../libmoon/solver/gradient/methods/core/famo_core.py) 维护任务 logits $w$。令 $z$ 为 $w$ 的 softmax， $d_i=L_i-L_i^{\min}+\epsilon\gt 0$。分母在反向传播中视为常数。

$$
c=\sum_i z_i/d_i,\qquad L_{\mathrm{model}}=\frac1c\sum_i z_i\log d_i,\qquad
g=\sum_i\frac{z_i}{cd_i}g_i.
$$

更新模型后，重新计算同一组任务的损失，用相对改善量更新 logits。

$$
\delta_i=\log d_i^{\mathrm{old}}-\log d_i^{\mathrm{new}},\qquad
g_w=(\mathrm{diag}(z)-zz^\top)\delta.
$$

实现对 $w$ 使用带权重衰减的 Adam。因此一次完整更新需要前后两次损失。

## Nash-MTL

[NashMTLCore](../libmoon/solver/gradient/methods/core/nash_mtl_core.py) 将 $g_i^\top g$ 看作任务的一阶收益。理想平衡关系是

$$
g=J^\top a,\qquad a_i(Ga)_i=1,\qquad a_i\gt 0.
$$

用 $s=\lVert G\rVert_F$ 缩放 Gram 矩阵后，约束写为 $\log(sa_i)+\log((Ga)_i/s)\ge0$。实现用上一组权重构造迭代近似问题，并按更新频率复用权重。理想关系描述求解目标，实际更新精度应结合求解状态判断。

## SDMGrad

[SDMGradCore](../libmoon/solver/gradient/methods/core/sdmgrad_core.py) 接受三份任务雅可比。 $J_0$ 用于最终方向， $J_1,J_2$ 构造交叉矩阵， $s$ 是梯度尺度。

$$
C=J_1J_2^\top/s^2,\qquad q=Ca+\lambda C\mathbf1/m.
$$

内循环以 $q$ 为权重梯度，做带动量的 SGD 并投影回单纯形。原始尺度对交叉矩阵对角线加 $10^{-4}$ 后逐项开方取均值。另一选项用两个自 Gram 矩阵对角线的均值替代交叉对角线，避免负根号。

$$
g=\frac{m}{1+\lambda}J_0^\top\left(a+\lambda\mathbf1/m\right).
$$

上式中 $\lambda$ 决定平均任务方向所占比例。把三份雅可比直接合并会改变交叉估计。
