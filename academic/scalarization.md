# 标量化方法

[方法目录与记号](README.md) · [标量化函数](../libmoon/util/scalarization.py) · [名称与默认值](../libmoon/util/constant.py)

令 $b_i=y_i-z_i$， $z$ 为平移基准，通常取零。每个偏好产生一个标量损失 $S$，对决策的梯度为 $J^\top\nabla_y S$。以下公式分别说明目标如何组合。沿负梯度更新时，较大的权重通常会对相应目标施加更大的下降压力。

## LS · 线性加权

$$
S=\sum_i w_i b_i,\qquad \nabla_y S=w.
$$

等值线是超平面。改变权重可以改变支撑点，但线性加权可能跳过非凸前沿内部。首页 Agg-LS 的预测大量重合，跨度大也可能只有两个簇。

## Tche · 加权切比雪夫

$$
S=\max_i w_i b_i.
$$

在唯一最大项 $k$ 处梯度为 $w_k g_k$。只有最大项提供梯度，换项时方向会跳变。这里直接取加权差的最大值，代码未对差取绝对值。PyTorch 实现用带维度的 max 选取并列项中的一个。

## mTche · 倒数加权

$$
S=\max_i b_i/w_i,\qquad w_i\gt 0.
$$

所有活跃项相等时有 $y-z=t w$。给定目标射线时，这种权重语义更直观。分量过小会放大梯度，输入须避开零。

## SmoothTche · 平滑最大值

$$
S=\mu\log\sum_i\exp(w_i b_i/\mu),\qquad
\frac{\partial S}{\partial y_i}=w_i\frac{\exp(w_i b_i/\mu)}{\sum_j\exp(w_j b_j/\mu)}.
$$

最大项与平滑值的差不超过 $\mu\log m$。温度越小越接近 Tche。首页 PSL 采用 $\mu=0.1$，代码别名为 STche 和 SoftTche。

## Soft-mTche · 平滑倒数加权

$$
S=\mu\log\sum_i\exp(b_i/(\mu w_i)).
$$

先对权重取倒数，再用前一节的平滑最大值。SmTche 和 SoftmTche 对应此式，容易与 STche 混淆。

## AASF · 增广标量化

$$
S=\mu\log\sum_i\exp(b_i/(\mu w_i))+\rho\sum_i w_i b_i.
$$

实现将平滑倒数加权和线性项相加。默认 $\rho=0.1$。线性项让较小的非主导分量也能持续影响更新。

## PNorm · 加权范数

$$
S=\left(\sum_i |w_i b_i|^q\right)^{1/q}.
$$

默认 $q=2$。当 $q$ 很大时，最大的加权绝对偏差主导损失。函数签名保留的 rho 参数未参与计算。

## PBI · 沿射线的距离与横向惩罚

$$
u=\frac{w}{\lVert w\rVert_2},\quad
d_1=b^\top u,\quad d_2=\lVert b-d_1u\rVert_2,\quad S=d_1+\lambda d_2.
$$

$d_1$ 度量投影， $d_2$ 度量偏离程度。训练函数默认 $\lambda=1$，首页 [PBI 指标](../libmoon/metrics/metrics.py)使用 $\lambda=5$。两处数值不可直接互换。

## COSMOS · 投影与方向一致性

$$
S=b^\top u-\gamma\frac{b^\top u}{\lVert b\rVert_2}.
$$

后一项奖励方向接近。分母要求 $b$ 非零。通过 get_agg_func 创建时默认 $\gamma=8$，直接调用底层 cosmos 函数的默认值为 10。首页 PSL 用前者。

## InvAgg · 逆乘积

$$
S=\frac{1}{\prod_i(z_i-y_i)^{w_i}},\qquad y_i\lt z_i.
$$

这里 $z$ 是严格上界，默认各分量为 1。等价地，可以最大化加权对数间隙之和。对间隙很小的目标惩罚会变大。代码遇到非正间隙直接报错。
