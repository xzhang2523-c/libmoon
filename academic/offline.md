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