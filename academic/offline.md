# Offline MOO

[方法手册](README.md) · [DOMOO](psl.md#domoo) · [SPREAD](finite.md#spread) · [实现](../libmoon/solver/offline/)

只给定历史观测 $\mathcal D=\{(x_i,y_i)\}_{i=1}^n$ 和决策边界，离线多目标优化要在没有新目标查询的条件下选出一批候选决策。训练和筛选都看不到真实目标函数。评估应在整批决策确定后进行。

| 入口 | 如何选解 | 示例 |
| --- | --- | --- |
| `libmoon.solver.offline.DOMOO` | 学习偏好到决策的映射，用离线样本估计可靠性，结合候选池筛选 | [DOMOO](../examples/domoo.py) |
| `libmoon.solver.offline.OfflineSPREAD` | 先拟合并冻结目标代理，再在代理上执行条件扩散和梯度引导 | [Offline SPREAD](../examples/offline_spread.py) |

## Offline SPREAD

把输入按决策边界缩放到单位立方体，目标按训练集的列均值 $\mu$ 和标准差 $s$ 标准化。常数列取 $s_j=1$。用均方误差训练多输出网络 $q_\phi$。

$$
\phi^*\in\arg\min_\phi\frac{1}{nm}
\sum_{i=1}^n\sum_{j=1}^m
\left(q_{\phi,j}(\tilde x_i)-\frac{y_{ij}-\mu_j}{s_j}\right)^2,\qquad
\hat F(x)=\mu+s\odot q_{\phi^*}(\tilde x).
$$

将 [SPREAD](finite.md#spread) 的目标替换为 $\hat F$。网络参数保持不变，梯度只对决策计算。`select` 不接收真实目标函数。

```python
from libmoon.solver.offline import OfflineSPREAD

solver = OfflineSPREAD([lower, upper], seed=0, surrogate_steps=3500)
result = solver.fit(X, Y).select(16)
assert result["true_evaluations"] == 0
candidates = result["x"]
predictions = result["y_pred"]
```

`predicted_front_indices` 标记预测结果中不被支配的候选。历史数据稀疏区域的预测可能偏乐观，因此应单独报告后续真实评估的结果。

## PCD

[Shrestha 等，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d5bda93cd36f470fc9b175bbcd9cddab-Abstract-Conference.html) · [示例](../examples/offline_generators.py)

给定固定的连续设计和最小化目标 $X,Y$，令 $o_i$ 为严格支配第 $i$ 个样本的样本数。对目标空间网格中的每个箱 $B$，计算权重

$$
w_B\propto\frac{|B|}{|B|+K}
\exp\left(-\frac{\sum_{i\in B}o_i}{\tau |B|}\right).
$$

`PCD.fit` 以此权重训练带目标条件的去噪网络，随机丢弃条件以学习无条件预测。`PCD.sample` 采用 $D_0+\gamma(D_y-D_0)$ 做无分类器引导，在递减噪声网格上用 Heun 步积分，最后一步用 Euler 法。

可通过 `targets` 传入原始单位的目标值。默认将观测按非支配层排序，在归一化改进空间中按参考方向配对，在目标值上做外推并加少量噪声。使用单纯形格点取代原实验的能量法方向。无需显式的目标代理模型。

## ParetoFlow

[Yuan 等，ICLR 2025](https://arxiv.org/abs/2412.03718) · [示例](../examples/offline_generators.py)

`ParetoFlow.fit` 从同一份连续离线数据学习速度场和多输出预测器。设 $x_0$ 为高斯噪声，$x_1$ 为标准化设计，$x_t=(1-t)x_0+t x_1$。速度场拟合 $x_1-x_0$，预测器 $g$ 拟合归一化后的目标改进量。引导阶段按方向 $w$ 更新速度。

$$
\hat x_1=x_t+(1-t)v_\theta(x_t,t),\qquad
\tilde v=v_\theta+\gamma\frac{1-t}{t}\nabla_{x_t}(w^\top g(\hat x_1)).
$$

`sample` 在邻域中交换带噪声的候选，用方向夹角过滤并按加权预测选择。锥内为空时保留夹角最小的候选。每个方向记录一个预测最优设计，可能存在重复。两种生成器都将结果限制在观测范围内，真实目标值仍需独立评估。
