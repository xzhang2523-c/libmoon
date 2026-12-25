# 从射线长度到超体积

[PSL 训练方法](psl.md) · [VLMOP2 复现](vlmop2-psl.md) · [方法手册](README.md)

为什么一个只接收单个偏好的网络能优化**整条前沿**的覆盖程度？关键是把支配区域的体积分解成各个方向上的积分。一次训练只需要计算所抽方向的贡献。

本节依据 Xiaoyuan Zhang、Xi Lin、Bo Xue、Yifan Chen 和 Qingfu Zhang 的 [Hypervolume Maximization: A Geometric View of Pareto Set Learning，NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/7a7f6cc5dc2a84fb4edf0feb8e5cfd50-Abstract-Conference.html)。前五节对应原文命题 1–3、式 (4)–(9) 和定理 1。最后的 VLMOP2 闭式计算是针对本仓库设置的推导。

## 1. 完整前沿给出最大的支配区域

按最小化约定，取比前沿更差的参考点 $r$，记可行目标集为 $Y=F(X)$，真实前沿为 $T$。对 $A\subseteq Y$，每个目标向量 $y\preceq r$ 贡献一个从 $y$ 到 $r$ 的长方体。HV 计算这些长方体并集的体积。

$$
D_r(A)=\bigcup_{y\in A, y\preceq r}\prod_{i=1}^m[y_i,r_i],
\qquad H_r(A)=\mathrm{vol}_m(D_r(A)).
$$

若每个可行目标向量都能被某个前沿点弱支配，则 $D_r(A)\subseteq D_r(T)$。这给出 $H_r(A)\le H_r(T)$。完整前沿达到上界，是[命题 1 和式 (3)](https://proceedings.neurips.cc/paper_files/paper/2023/file/7a7f6cc5dc2a84fb4edf0feb8e5cfd50-Paper-Conference.pdf#page=3)采用 HV 训练 PSL 的出发点。固定只能返回 20 个点时，可选集合受基数限制。HV 相同也不能区分映射到同一目标值的不同决策，或只相差零体积边界的区域。

## 2. 从二维面积看方向期望

从 $r$ 沿 $-\lambda$ 发射射线， $\lambda$ 为各分量严格为正的单位向量。射线上一点 $r-t\lambda$ 落在某个长方体内，等价于每一维都满足 $t\le(r_i-y_i)/\lambda_i$。一个点能覆盖的长度由最先触及的面决定。多个点覆盖的区间都从零开始，所以并集只需要取最大长度。

$$
\rho(y,\lambda)=\min_i\frac{r_i-y_i}{\lambda_i},\qquad
R_A(\lambda)=\sup_{y\in A}\max(0,\rho(y,\lambda)).
$$

在二维取 $\lambda=(\sin\theta,\cos\theta)$， $\theta$ 在 $[0,\pi/2]$ 上均匀采样。半径为 $t$ 处的面积元为 $t dt d\theta$。先沿射线积分就得到平方项。

$$
H_r(A)=\int_0^{\pi/2}\int_0^{R_A(\lambda)}t dt d\theta
=\frac12\int_0^{\pi/2}R_A(\lambda)^2 d\theta
=\frac{\pi}{4}\mathbb E_\theta[R_A(\lambda)^2].
$$

同理，在正正交象限的单位球面上按均匀面积采样方向，径向积分产生 $m$ 次幂。[式 (4)–(6)](https://proceedings.neurips.cc/paper_files/paper/2023/file/7a7f6cc5dc2a84fb4edf0feb8e5cfd50-Paper-Conference.pdf#page=4)把有限集的最大值推广到所有可行决策。

$$
H_r(T)=c_m\mathbb E_\lambda[R_T(\lambda)^m],\qquad
c_m=\frac{\pi^{m/2}}{2^m\Gamma(m/2+1)}.
$$

**采样细节**。二维均匀角度与均匀圆弧一致。三维及以上要区分均匀球面和逐角均匀采样，后者通常需要考虑球面面积元。[仓库方向采样器](../libmoon/solver/psl/hv1_workflow.py)沿用作者的角度采样，并把方向分量截到 [0.01, 0.99]。带截断的训练均值不能直接当作无偏的几何体积估计。

## 3. 哪个偏好能得到指定的前沿点

[命题 2](https://proceedings.neurips.cc/paper_files/paper/2023/file/7a7f6cc5dc2a84fb4edf0feb8e5cfd50-Paper-Conference.pdf#page=4)考虑恰好在射线上的 $y^\ast$。设 $r-y^\ast=t\lambda$，即所有分量的比值相等。

- 若另一个点的最小比值大于 $t$，它的所有目标都严格小于 $y^\ast$ 的对应目标。这与弱 Pareto 最优矛盾。
- 若另一个不同的目标向量也达到 $t$，它逐分量不劣且至少一项更好。这与 Pareto 最优矛盾。

所以，弱 Pareto 最优足以让 $y^\ast$ 成为该方向的一个最优解。Pareto 最优还能保证目标向量的唯一性。该结论以射线上的点确实存在为前提。对于不连通前沿，射线可能落在支配区域的边界而没有对应的精确前沿点。

[命题 3](https://proceedings.neurips.cc/paper_files/paper/2023/file/7a7f6cc5dc2a84fb4edf0feb8e5cfd50-Paper-Conference.pdf#page=6)还解释了方向子问题的几何性质。对固定方向和阈值 $t$，

$$
\lbrace x:\rho(F(x),\lambda)\ge t\rbrace
=X\cap\bigcap_i\lbrace x:f_i(x)\le r_i-t\lambda_i\rbrace.
$$

在凸决策域上，每个目标拟凸时，右侧是凸集的交，因此径向长度对 $x$ 拟凹。若各目标凸，则它对 $x$ 凹。把 $x$ 替换成神经网络输出后，这些结论通常不会自动传递到网络参数。

## 4. HV1 和 HV2 如何变成可训练损失

记网络在方向 $\lambda$ 下的预测为 $y_\beta(\lambda)=F(h_\beta(\lambda))$。计算真实集合 HV 时，每条射线要在整个输出集合上取最优点。HV1 只用这条射线对应的预测，因此可以逐样本反向传播。

**HV1 从参考点出发。** 令 $s=\rho(y_\beta(\lambda),\lambda)$。按[式 (7)](https://proceedings.neurips.cc/paper_files/paper/2023/file/7a7f6cc5dc2a84fb4edf0feb8e5cfd50-Paper-Conference.pdf#page=5)最大化

$$
\bar H_1(\beta)=c_m\mathbb E_\lambda[\phi(s)],\qquad
\phi(s)=\begin{cases}
s^m & s\ge0,\\
s & s\lt 0.
\end{cases}
$$

对每个方向，配对预测的贡献不超过整个网络输出集合中最好的贡献。令 $A_\beta$ 为所有输出目标向量构成的集合，在相同几何方向测度下有

$$
\bar H_1(\beta)\le H_r(A_\beta)\le H_r(T).
$$

若几乎处处都学到了该方向的最佳半径，两端就相等。这也说明了只看集合 HV 的局限。把同一批点与输入方向重新配对，集合 HV 不变，方向损失与 Cross Angle 却可能改变。

**HV2 从理想点出发。** 令 $z$ 为逐目标下界。[式 (8)](https://proceedings.neurips.cc/paper_files/paper/2023/file/7a7f6cc5dc2a84fb4edf0feb8e5cfd50-Paper-Conference.pdf#page=5)以外包长方体体积减去一个径向项。

$$
\bar H_2(\beta)=\prod_i(r_i-z_i)
-c_m\mathbb E_\lambda\left[\left(\max_i\frac{y_{\beta,i}(\lambda)-z_i}{\lambda_i}\right)^m\right].
$$

第一项与网络无关。训练时只需最小化后面的期望，方向相对理想点计算。参见 [HV1 的分支处理](psl.md#hv1)与 [HV2 的损失](psl.md#hv2)。二者省略了不影响优化器方向的正常数。

## 5. 泛化界究竟约束什么

[式 (9) 和定理 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/7a7f6cc5dc2a84fb4edf0feb8e5cfd50-Paper-Conference.pdf#page=7)讨论的是 **PSL-HV1**。记 $H=\bar H_1$， $\widehat H$ 为 $N$ 个独立方向的样本均值估计， $\beta^\ast$ 为模型类中的总体最优参数， $\widehat\beta$ 为训练得到的参数。将三个中间量插入差值，再用三角不等式。

$$
\begin{aligned}
H_r(T)-H(\widehat\beta)
&\le |H(\widehat\beta)-\widehat H(\widehat\beta)|\\
&\quad+|\widehat H(\widehat\beta)-\widehat H(\beta^\ast)|\\
&\quad+|\widehat H(\beta^\ast)-H(\beta^\ast)|\\
&\quad+|H(\beta^\ast)-H_r(T)|.
\end{aligned}
$$

第一项和第三项是泛化误差。第二项比较两个模型的经验目标。第四项衡量模型类的表达能力与完整前沿间的差距。若把第二项保留为带符号的差 $\widehat H(\beta^\ast)-\widehat H(\widehat\beta)$，它至多等于经验最优值减去训练所得值。这样能单独看优化误差。

定理假设各目标为 Lipschitz 函数，网络各层权重的 Frobenius 范数有界，激活函数为 1-Lipschitz 且正齐次。还要求相关目标与参考点之间的间隙统一满足 $0\lt b\le r_i-y_i\le B$。固定模型规模、问题维数及上述常数后，两项泛化误差的高概率界随独立方向数按 $O(N^{-1/2})$ 缩小。

**不能由此推出 Adam 训练若干步后一定找全前沿。** 例如，若用 $\epsilon_{\mathrm{gen}}$ 表示统一泛化误差上界，则

$$
H_r(T)-H(\widehat\beta)
\le 2\epsilon_{\mathrm{gen}}+
\left(\sup_\beta\widehat H(\beta)-\widehat H(\widehat\beta)\right)
+\left(H_r(T)-H(\beta^\ast)\right).
$$

多采样主要针对第一项。优化精度和模型表达能力还需分别控制。首页六种训练规则未使用 HV1，输出层还含 Sigmoid。表中的 20 是评估偏好数，3,000 是更新次数，都不能直接代入定理当作独立方向样本量。

## 6. 用 VLMOP2 做一次可复算的检查

下面是对[本仓库 VLMOP2](README.md#符号与一个贯穿示例)的应用。取 $r=(1,1)$，前沿参数 $t\in[-1,1]$。两个方向间隙的比值为

$$
\frac{1-f_1(t)}{1-f_2(t)}
=\frac{\exp(-(t-1)^2)}{\exp(-(t+1)^2)}
=\exp(4t).
$$

一个间隙递增，另一个递减。最大化两项比例中的较小值时，先让它们相等，再把超出范围的解截到端点。

$$
t^\ast(\theta)=\min\left(1,\max\left(-1,\frac14\log\frac{\sin\theta}{\cos\theta}\right)\right).
$$

对角线方向给出 $t^\ast=0$，此时两个目标都等于 $1-e^{-1}$。极端方向由端点控制。代入第二节的角度积分，或直接沿横轴求支配面积，得到相同的连续前沿 HV。

$$
H_{(1,1)}(T)=e^{-4}+2e^{-2}\int_{-1}^{1}e^{-2t^2} dt
\approx 0.3421155931.
$$

其中 $e^{-4}$ 来自最右侧端点至参考点横坐标之间的矩形。漏掉它会低估面积。[数值测试](../tests/test_vlmop2_psl.py)分别用射线积分和误差函数闭式验证该值。

首页 PMGDA 的 20 点平均 HV 为 0.319022。即使每条测试射线都命中真实前沿，用有限个矩形覆盖弯曲区域也会留下缺口。用相同的 20 条**原点偏好射线**精确求交，离散 HV 约为 0.31909。它是固定射线下的对照值，不是所有 20 点集合的上界。注意本节理论的射线从参考点发出，首页偏好角从原点量起。
