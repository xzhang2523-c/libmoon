# 黑盒优化与候选选择

[方法目录](README.md) · [统一 MOBO 入口](../libmoon/solver/mobo/unified_workflow.py) · [仅目标值接口](../libmoon/solver/value_only_ea.py)

一次真实查询返回完整目标向量。记 $A$ 为已观测的非支配目标集， $z$ 为理想点。下文以最小化写。代理预测、内部搜索与真实观测要分别计数。

## ES-LS 和 ES-MGDA

[反向成对扰动](../libmoon/util/zero_order.py) 每步取 $P$ 个标准高斯方向 $u_k$。用 $\Pi_X$ 表示有界时的截断投影。

$$
\widehat J=\frac{1}{2P\sigma}\sum_{k=1}^P
\left[F(\Pi_X(x+\sigma u_k))-F(\Pi_X(x-\sigma u_k))\right]u_k^\top.
$$

[ES-LS](../libmoon/solver/zeroth_order.py) 以固定线性权重 $w$ 取 $\widehat J^\top w$。ES-MGDA 在单纯形上最小化 $\lVert\widehat J^\top a\rVert_2^2$，再用该组合更新。只估计一次雅可比就需 $2P$ 次向量查询，边界截断也会影响方向估计。

## Sobol

用扰乱后的 Sobol 序列 $u_k\in[0,1]^d$ 填充有界空间。

$$
x_k=l+(b-l)\odot u_k.
$$

下一点由序列位置决定。它也可用作多种方法的共同初始设计，用于控制初值差异。

## NSGA-II

[仅目标值接口](../libmoon/solver/value_only_ea.py)调用 pymoo 的 NSGA-II。对父代和子代合并集合做非支配分层，优先选择层号小的个体。遇到装不下的最后一层，按拥挤距离优先保留稀疏区域。

$$
D_k=\sum_{i=1}^m\frac{y_{k_i^+,i}-y_{k_i^-,i}}{\max_j y_{ji}-\min_j y_{ji}}.
$$

$k_i^+,k_i^-$ 是在该层按目标 $i$ 排序后的相邻位置。上式给出排序所用的相对尺度。常量列无贡献，边界与重复点由后端处理。

## MOEA/D

每个权重 $w^k$ 对应一个标量子问题。公开预算接口采用具有局部邻域的切比雪夫分解。

$$
S_k(y)=\max_i w_i^k|y_i-z_i|.
$$

若新个体在某个邻居的子问题上标量值更低，可替换该邻居。仓库还保留[独立的分解函数](../libmoon/solver/moea/utils/decomposition.py)，包含加权和、Tche、mTche 与 PBI。基准预算接口由 pymoo 驱动。

## SMS-EMOA

[论文](https://www.sciencedirect.com/science/article/pii/S0377221706005443) · [实现](../libmoon/solver/moea/backend.py) · [五种子结果](../results/moea/README.md)

每次从大小为 $\mu$ 的种群生成一个子代，把合并后的 $\mu+1$ 个解按非支配等级分层。设 $F$ 是最末层，$r$ 是选择使用的参考点。对层内个体 $y$，其独占的超体积贡献为

$$
\Delta(y;F,r)=\mathrm{HV}(F;r)-\mathrm{HV}(F\setminus\{y\};r).
$$

删除贡献最小的个体，种群恢复到 $\mu$。若末层只有一个个体，则直接删除该个体。pymoo 在选择时按当前种群的目标范围进行归一化。比较曲线对历次评估的解使用固定参考点，避免不同轮次的评价尺度发生变化。

## MOEA/D-PFL

[带前沿学习的实现](../libmoon/solver/moea/moead_pfl.py) 用当前种群拟合角度到目标空间的映射，再调节分解方向。

$$
\min_\psi\sum_k\lVert H_\psi(\theta_k)-y_k\rVert_2^2,\qquad
\max_\theta\min_{i\ne j}\lVert H_\psi(\theta_i)-H_\psi(\theta_j)\rVert_2.
$$

这里预测的是前沿上的目标向量。PSL 的网络则从偏好产生可提交给目标函数的决策。

## DirHV-EGO

[DirHV-EGO](../libmoon/solver/mobo/methods/dirhvego_solver.py) 先为每个正方向 $u$ 求观测前沿给出的改进阈值。

$$
t(u)=\min_{y\in A}\max_i\frac{y_i-z_i}{u_i},\qquad
\xi(u)=z+t(u)u.
$$

对输入参考向量 $w$，实现将 $1.1w-z$ 单位化得到 $u$。设代理的均值和标准差为 $\mu_i,s_i$， $\Phi,\phi$ 是标准正态分布函数与密度。用各目标的独立期望改进乘积评价候选。

$$
a_i=\frac{\xi_i-\mu_i}{s_i},\qquad
E(x,u)=\prod_i\left[(\xi_i-\mu_i)\Phi(a_i)+s_i\phi(a_i)\right].
$$

当 $s_i=0$，该项取 $\max(\xi_i-\mu_i,0)$。内部用分解搜索寻找候选。批量贪心选择见[数值实现](../libmoon/solver/mobo/methods/numerics.py)。

## PSL-DirHV-EI

[PSL-DirHV-EI](../libmoon/solver/mobo/methods/psldirhvei_solver.py) 直接将参考向量单位化，用上节的阈值和乘积训练 $x=h_\theta(w)$，反传负采集梯度。对候选和方向组成的分数矩阵 $E_{ij}$，逐个增加候选时使用

$$
i^{\ast}=\arg\max_{i\notin S}\sum_j\max(0,E_{ij}-\beta_j),\qquad
\beta_j\leftarrow\max(\beta_j,E_{i^{\ast}j}).
$$

$\beta$ 初值为零。已经被批内某个候选覆盖的改进不会重复贡献同样的分数。

## PSL-MOBO

[PSL-MOBO](../libmoon/solver/mobo/methods/pslmobo_solver.py) 对代理预测构造下置信界，并对每个偏好找到主导目标。

$$
b_i(x)=\mu_i(x)-0.1s_i(x),\qquad
k=\arg\max_i w_i(b_i(x)-z_i).
$$

把 $w_k\nabla_x b_k$ 归一化后反传给条件网络。生成候选后，用下置信界向量计算贪心超体积增量。代理的乐观估计不能当作实测前沿。

## qLogEHVI

[qLogEHVI](../libmoon/solver/mobo/qlogehvi_workflow.py) 通过 BoTorch 优化一批候选 $Q$ 的对数期望超体积改进。对应的理想统计量为

$$
\log\mathbb E\left[HV(A\cup F(Q);r)-HV(A;r)\right].
$$

期望针对候选目标的联合后验。后端使用采样和数值平滑，直接对极小改进取对数可能得到负无穷。实现向最大化接口传入相应符号变换后的数据。

## qLogNParEGO

[qLogNParEGO](../libmoon/solver/mobo/qlognparego_workflow.py) 对随机权重构造增广切比雪夫标量化。按最小化约定，令 $b$ 为归一化后的目标差，一个等价的标量化写法是

$$
s_w(y)=\max_i w_i b_i+\rho\sum_i w_i b_i.
$$

对每次联合后验采样，比较基线最佳标量损失与加入候选后的最佳值，再对正改进取期望并在对数域求解。基线值也随采样变化。具体归一化、平滑和顺序批选择由 BoTorch 后端完成。

## JES

[Tu, Gandy, Kantas & Shafei, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/4086fe59dc3584708468fba0e459f6a7-Abstract-Conference.html) · [Authors' code](https://github.com/benmltu/JES) · [BoTorch contribution](https://github.com/meta-pytorch/botorch/pull/1458) · [LibMOON adapter](../libmoon/solver/mobo/jes.py)

Joint Entropy Search asks how much a batch of noisy observations $Y_Q$ would reveal about the Pareto set $X^*$ and its front $F^*$ given the observations $D$. The target information gain is

$$
a(Q)=I(Y_Q;(X^*,F^*)\mid D)
=H(Y_Q\mid D)-\mathbb{E}_{X^*,F^*\mid D}\left[H(Y_Q\mid D,X^*,F^*)\right].
$$

LibMOON negates and standardizes each loss before fitting independent Gaussian processes. BoTorch samples paired sets and fronts with `sample_optimal_points` and partitions the dominated regions with `compute_sample_box_decomposition`. Its [multi-objective JES acquisition](https://botorch.readthedocs.io/en/stable/_modules/botorch/acquisition/multi_objective/joint_entropy_search.html) uses a lower bound on information gain. We optimize all points in $Q$ jointly with `optimize_acqf`. Only evaluations of the physical designs consume the query budget.

## STAGE-BO

[Yang et al., ICML 2026](https://proceedings.mlr.press/v306/yang26af.html) · [Authors' code](https://github.com/YangYaohong1/STAGE-BO/tree/0334f55958af1a197af5bed823b94c78dc68c867) · [LibMOON implementation](../libmoon/solver/mobo/stage_bo.py)

Let $Y$ be the observed loss vectors. Draw a posterior function for each objective and estimate the sampled front $P$ using NSGA-II. Scale distances by the diagonal matrix $D$ of observed objective ranges, replacing a zero range by one. Pick the point most distant from the observations.

$$
c=\arg\max_{p\in P}\min_{y\in Y}\lVert D^{-1}(p-y)\rVert_2.
$$

Cycle through the primary objective $k$. For each $j\ne k$, impose an upper bound $\epsilon_j=\max(c_j,\min_{y\in Y}y_j)$. If no observation meets all bounds together, relax them just enough to include the observation with the smallest scaled violation norm. Let $w_k=1$ and $w_j=10^{-3}$ otherwise. With best feasible observed value $b$ of $w^\top y$, the acquisition under independent Gaussian predictions is

$$
a(x)=\mathbb E[(b-w^\top F(x))_+]\prod_{j\ne k}\Phi\left(\frac{\epsilon_j-\mu_j(x)}{\sigma_j(x)}\right).
$$

LibMOON optimizes the log of this expression. Each pending query temporarily takes its posterior mean for the next selection in a batch.

## MOCOBO

[Maus et al., NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/hash/6de2e84b8da47bb2eb5e2ac96c63d2b0-Abstract-Conference.html) · [Authors' code](https://github.com/nataliemaus/mocobo/tree/aa9a2e0e2f28ae1b6ab7e6068608a4f12850e882) · [LibMOON implementation](../libmoon/solver/mobo/mocobo.py)

Choose $K$ designs to cover $T>K$ objectives. In minimization coordinates, different rows of a set $S$ can supply the best values for different objectives.

$$
L(S)=\sum_{j=1}^T\min_{y\in S}y_j.
$$

Let $G_K(Y)$ greedily add the row yielding the lowest new loss until it selects $K$ rows. Given incumbent loss $b$, evaluate each candidate using joint GP draws $f_s$ across the candidate pool. A draw contributes zero if the new row is absent from the resulting cover.

$$
\widehat{\mathrm{ECI}}(x)=\frac{1}{M}\sum_{s=1}^{M}
\left[b-L\left(G_K(Y\cup\{f_s(x)\})\right)\right]_+ .
$$

Each trust region is centered on a member of the best cover seen so far. Rank its candidates by estimated coverage improvement. For $T=2$ and $K=1$, the loss becomes $y_1+y_2$. The reported HV still uses all measured points.

## MOBO-OSD

[NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/hash/18e780ccbd60697ea4a0184f1e680660-Abstract-Conference.html) · [Authors' code](https://github.com/LamNgo1/mobo-osd) · [LibMOON implementation](../libmoon/solver/mobo/osd.py) · [Example](../examples/mobo_osd.py)

Ngo, Ha, Chan and Zhang propose batches along search lines through an approximation of the convex hull of individual minima. For minimization, standardize the observations for each objective. Write $l,h$ for their componentwise minima and maxima. The anchors are $l+(h_i-l_i)e_i$. Each simplex weight vector gives a convex combination $u$ of the anchors. The quasi-normal is $n=(l-h)/\|l-h\|_2$ for a nonzero range.

Let $\mu,\sigma$ denote the independent GP posterior means and latent standard deviations. For each origin, solve the constrained projection problem

$$
\max_{x\in[0,1]^d}\lambda(x),\qquad
\lambda(x)=n^\top(\mu(x)-u),\qquad
|\mu_i(x)-u_i-\lambda(x)n_i|\leq\delta\sigma_i(x).
$$

Among feasible restarts, maximize exclusive hypervolume contribution in the two coordinates $(-\lambda,\|\mu-u-\lambda n\|_2)$. Linearizing the box-constrained KKT conditions yields local tangent directions. Perturb the representative along those directions, then keep high projections in each line's cell.

For each batch slot choose a candidate $x$ from a least-used available patch by maximizing

$$
HV(Y\cup\{\mu(x)\};r)-HV(Y;r).
$$

Append the posterior mean as a temporary observation and refit before choosing the next slot. These Kriging Believer predictions never enter the reported front.

## SMOG

[论文](https://arxiv.org/abs/2601.22131v2) · [实现](../libmoon/solver/mobo/smog.py) · [正弦函数示例](../examples/smog.py) · [接口](../docs/API_REFERENCE.md#smog)

SMOG 利用相关任务的历史观测构造目标任务的多输出高斯过程。对每个源任务 $s$ 单独拟合，得到后验均值 $\hat\mu_s(x)$ 和跨目标协方差 $\hat K_s(x,x')$。令 $W_s$ 是对角矩阵，每个任务对每个目标有独立的有符号权重，目标任务的先验为

$$
\mu_t(x)=\sum_s W_s\hat\mu_s(x),\qquad
K_t(x,x')=K_0(x,x')+\sum_s W_s\hat K_s(x,x')W_s^\top.
$$

$K_0$ 描述源任务无法解释的残差。这里使用 $K_0(x,x')=k(x,x')B$，其中 $k$ 为 RBF 核，$B$ 采用论文式 (10) 的等相关结构。

$$
B=(1-\rho)\,\mathrm{diag}(\sigma_1^2,\ldots,\sigma_m^2)
+\rho\,\sigma\sigma^\top,\qquad
-\frac{1}{m-1}\leq\rho\leq 1 .
$$

冻结各源任务模型，在目标数据上拟合 $W_s$ 和残差核参数。把目标观测按样本和目标展开，令 $A=K_t(X,X)+\Sigma_\mathrm{noise}$，则条件后验为

$$
\mu_*(x)=\mu_t(x)+K_t(x,X)A^{-1}(y-\mu_t(X)),
$$

$$
K_*(x,x')=K_t(x,x')-K_t(x,X)A^{-1}K_t(X,x').
$$

实现使用 Cholesky 分解求解线性系统，缓存源任务后验在目标训练点上的矩阵。对每批候选，使用该联合后验和 [qLogEHVI](#qlogehvi) 选点。源任务的历史数据不占用目标任务查询预算。
