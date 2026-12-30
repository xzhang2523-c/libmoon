# Online MOO

[方法手册](README.md) · [实现](../libmoon/solver/online/omd_tch.py) · [VLMOP1 示例](../examples/online_tch.py)

Meitong Liu、Xiaoyuan Zhang、Chulin Xie、Kate Donahue 和 Han Zhao 在
[Adaptive Online Mirror Descent for Tchebycheff Scalarization in Multi-Objective Learning](https://openreview.net/forum?id=MUTRffB3af)
（TMLR 2026）中提出了以下两种算法。每轮在当前参数上计算所有目标的损失，同步更新参数和对偶权重。两种方法对同一段训练轨迹给出不同的最终解。

## OMD-TCH

固定偏好 $w\in\Delta_m$，可选参考点 $z$ 默认为零。对每个目标定义 $s_i(\theta)=w_i(f_i(\theta)-z_i)$。最大分量可以写为单纯形上的线性最大化：

$$
\min_{\theta\in\Theta}\max_i s_i(\theta)
=\min_{\theta\in\Theta}\max_{\lambda\in\Delta_m}
\lambda^\top s(\theta).
$$

算法 1 从均匀的 $\lambda_1$ 开始。在第 $t$ 轮，用**更新前**的权重计算一次向量与雅可比矩阵的乘积：

$$
\theta_{t+1}=\Pi_\Theta\left(\theta_t-\eta_\theta
\sum_i\lambda_{t,i}w_i\nabla f_i(\theta_t)\right).
$$

对偶变量有两种更新方式。PGD 把上升后的权重投影到概率单纯形。EG 在对数空间累加得分再归一化：

$$
\lambda_{t+1}=\Pi_{\Delta_m}(\lambda_t+\eta_\lambda s(\theta_t))
\quad\text{或}\quad
\lambda_{t+1,i}=\frac{\lambda_{t,i}\exp(\eta_\lambda s_i(\theta_t))}
{\sum_j\lambda_{t,j}\exp(\eta_\lambda s_j(\theta_t))}.
$$

`OMDTCH.solution()` 返回已评估的 $T$ 个参数的平均值 $\bar\theta=T^{-1}\sum_{t=1}^T\theta_t$。只需存一份滚动均值。第 $T$ 轮结束时在线参数已前进到 $\theta_{T+1}$，它不参与本次平均。

## AdaOMD-TCH

算法 2 沿用 [OMD-TCH](online.md#omd-tch) 的参数和权重更新。每轮给当前参数一单位质量，按**原始损失向量**维护训练轨迹中的非支配集合 $P_t$。支配要求所有分量不大于另一点，且至少一项严格更小。目标值完全相同的两个参数都保留。

1. 若有 $k$ 个历史点支配新点，给每个支配点增加 $1/k$，不保存新点。
2. 若新点支配若干历史点，把这些点的全部累计质量转给新点，再移除被支配点。
3. 若新点和所有历史点互不支配，以质量 1 加入集合。

每轮后质量总和等于已观察的轮数。最终对保留的**参数**做加权平均：

$$
\sum_{j\in P_t}\gamma_j=t,\qquad
\tilde\theta=\frac{1}{T}\sum_{j\in P_T}\gamma_j\theta_j.
$$

例如依次观察损失 $(1,4)$、$(4,1)$、$(5,5)$，第三个点的质量由前两点平分，两者各有 $1.5$。下一点 $(1,3)$ 只支配第一个点，因此它继承 $1.5$，加上自身的 1，合计 $2.5$。

归档需要为每个保留点保存一份参数和损失。若所有轮次都互不支配，存储量会随轮数线性增长。比较跨轮损失时应保持目标定义和尺度一致。小批量噪声会影响支配判断。
