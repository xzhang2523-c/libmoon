# Pareto 集学习

[方法目录与记号](README.md) · [六种方法的复现实验](vlmop2-psl.md) · [训练代码](../scripts/vlmop2_psl/train.py)

## PSL 理论与超体积

从参考点发出一条射线，求出它在支配区域内的长度。二维中对长度的平方按角度积分，就能恢复整块面积。这是用单个方向样本训练网络的几何依据。详见 [从射线长度到超体积](psl-theory.md)，其中推导了 NeurIPS 2023 论文的两种代理目标，并用 VLMOP2 核对连续前沿与 20 点评估的差别。

## 从多个决策到一个条件模型

有限解方法为每个偏好单独保存 $x_k$。Pareto set learning（PSL）训练同一个映射 $h_\theta$，因此参数更新会同时改变多个偏好对应的决策。

$$
p\sim\mathrm{Dirichlet}(1,1),\qquad
x=h_\theta(p),\qquad y=F(x).
$$

在 VLMOP2 上，[SimplePSLModel](../libmoon/model/simple.py) 用四层宽度为 256 的 ReLU 隐层。末层输出 $s_\theta(p)$，再按变量上下界 $l,b$ 变换。

$$
h_\theta(p)=l+(b-l)\odot\mathrm{sigmoid}(s_\theta(p)).
$$

训练时每步重新抽取 $B$ 个偏好。测试时锁定网络，按同一顺序输入 20 个确定的偏好。图中蓝点乘 0.4 只为避免与预测点重叠，计分使用未缩放的偏好。

## 首页六种规则

前四种使用 [BasePSLSolver](../libmoon/solver/psl/core_psl.py) 的标量化分支。令 $y_b=F(h_\theta(p_b))$， $u_b=p_b/\lVert p_b\rVert_2$，每次最小化批均值。

$$
L(\theta)=\frac1B\sum_{b=1}^B S(y_b,p_b).
$$

### COSMOS

$$
S(y,p)=u^\top y-8\frac{u^\top y}{\lVert y\rVert_2}.
$$

第一项衡量目标投影，第二项鼓励方向一致。方向角小也可能遗漏前沿端点，可同时查看 Span。

### Agg-LS

$$
S(y,p)=p_1y_1+p_2y_2.
$$

网络对不同偏好共享参数，仍要面对线性加权只能选取支撑点的问题。图 4 中间跨过空白区的一条橙线只连接相邻预测，不能视作沿线有密集预测。

### Agg-Tche

$$
S(y,p)=\max(p_1y_1,p_2y_2).
$$

两项相等时 $y_1/y_2=p_2/p_1$。从第一项切换到第二项时，活跃目标的梯度随之改变。

### SmoothTche

$$
S(y,p)=0.1\log\left(\exp(10p_1y_1)+\exp(10p_2y_2)\right).
$$

平滑使两个目标都可影响反向传播。固定温度会改变最优解的位置。更一般的形式见[标量化章节](scalarization.md)。

### EPO

每个样本先求 $J_b=\partial F/\partial x$，根据加权目标的不平衡程度解 [EPO 线性规划](finite.md#epo)，得到 $a_b$。把系数视作常量，按当前实现对样本维和目标维一起取均值。

$$
L_{\mathrm{step}}=\frac{1}{Bm}\sum_b a_b^\top y_b,\qquad
\nabla_\theta L_{\mathrm{step}}=\frac{1}{Bm}\sum_b
\left(\frac{\partial h_\theta(p_b)}{\partial\theta}\right)^\top J_b^\top a_b.
$$

偏好在此指定目标射线。实现对每个偏好取倒数来计算不平衡程度。一个批次只更新一次网络。

### PMGDA

对每一行计算偏离射线的距离 $h_b$。使用[预测与校正公式](finite.md#pmgda)得到能在原始雅可比上重构方向的系数。

$$
a_b=\begin{cases}
a_b^{\mathrm{pred}} & h_b\le 0.01,\\
a_b^{\mathrm{corr}} & h_b\gt 0.01.
\end{cases}
$$

把 $a_b$ 代入与 EPO 相同的网络梯度公式。预测与校正可能在同一批中同时出现。权重随当前模型变化，训练日志的单步加权值不宜直接用来给六种方法排名。

[批量代码](../scripts/vlmop2_psl/directions.py)只用于本次双目标、跨样本独立的 VLMOP2。独立性保证对整列求和后按行求导仍得到本行雅可比。若任务跨样本耦合，该简化一般不成立。逐样本核对与分支测试见[测试代码](../tests/test_vlmop2_psl.py)。

## 其他条件学习方法

下面两种规则以正角度方向 $d$ 为条件。它们支持二或三目标，未列入首页六方法的比较。

### HV1

[HV1 损失](../libmoon/solver/psl/hv1_workflow.py) 从参考点 $r$ 沿负方向量到候选目标。每个样本的有符号径向长度为

$$
\rho=\min_i\frac{r_i-y_i}{d_i},\qquad
L=-\frac1B\sum_b \phi(\rho_b).
$$

paper 变体在 $\rho\ge0$ 时取 $\phi(\rho)=\rho^m$，其余取 $\rho$。author 变体在三目标时始终取三次方，在双目标时仅对严格正的长度取平方。因此负长度或零点处的导数需要按变体解释。

### HV2

[HV2 工作流](../libmoon/solver/psl/hv2_workflow.py)调用[共享损失函数](../libmoon/solver/psl/multimnist_preference_workflow.py)。理想点 $z$ 必须逐分量不大于损失。

$$
L=\frac1B\sum_b\max_i\left(\frac{y_{bi}-z_i}{d_{bi}}\right)^m.
$$

HV2 从理想点向外计算最大比例，取幂放大较大的间隙。实现用 amax 在并列项间分配梯度。它与 HV1 都是方向条件下的训练准则，评估整组预测时另算 HV。

### 条件图像分类器

[MultiMNIST](../libmoon/solver/psl/multimnist_workflow.py) 可以让条件模型输出分类器参数。令 $W=H_\theta(p)$，任务 $i$ 的批量交叉熵为

$$
y_i(W)=-\frac1n\sum_{j=1}^n\log P_W(c_{ij}\mid x_j,i).
$$

把 $y$ 送入相应的标量化、HV 或方向规则，通过 $W$ 反传到 $\theta$。不同训练器使用的求和轴要分清，例如图像偏好工作流对任务求和再对条件取均值。另见 [CIFAR 条件 HV2](../libmoon/model/cifar100_conditional_hv2.py)。

## DOMOO

[论文](https://github.com/YaolinWen/DOMOO/blob/6413be124a2f21b4059d591268f9802dd0882ceb/paper/paper.pdf) · [作者仓库](https://github.com/YaolinWen/DOMOO) · [实现](../libmoon/solver/psl/domoo.py) · [示例与配置](../docs/DOMOO.md)

给定固定的离线数据 $\mathcal D=\{(x_i,y_i)\}$，分别拟合各目标的代理 $\hat f_i$。用离线数据逐目标归一化，取离线非支配集 $P$。令 $x=h_\phi(\lambda)$，使用增广切比雪夫损失

$$
g(\lambda,\phi)=
\max_i\lambda_i(\hat f_i(x)-z_i^\star+\epsilon)
+\rho\sum_i\lambda_i\hat f_i(x).
$$

预训练时从 $P$ 抽取 $y$，将各分量 $1/\max(y_i-z_i^\star,\epsilon_0)$ 归一化为权重。探索阶段从均匀 Dirichlet 分布采样。嵌套阶段先更新偏好，再固定偏好更新网络。

$$
\lambda_b^+=\Pi_\Delta\left(\lambda_b-\eta_\lambda R(h_\phi(\lambda_b))\nabla_{\lambda_b}g(\lambda_b,\phi)\right),
\qquad
\phi^+=\phi-\frac{\eta_\phi}{B}\sum_b\nabla_\phi g(\lambda_b^+,\phi).
$$

偏好梯度经过 $h_\phi$，外层用 Adam 实现上式的梯度更新。能量网络用离线前沿样本和 Langevin 负样本训练。记两组样本的平均能量为 $\bar E_P,\bar E_Q$。当能量间隔为正且足够大时，使用

$$
R(x)=c\min\left(1,\max\left(0,\frac{\bar E_Q-E(x)}{\bar E_Q-\bar E_P}\right)\right).
$$

候选池合并偏好网络生成的解和代理模型上的搜索结果。先用平移后的离线前沿贪心减少下式，再用预测超体积增量填满剩余名额。记 $s=\max_{y\in P}\min_i y_i$。

$$
\mathrm{IGD}_{\mathrm{offline}}(S)=
\frac{1}{|P|}\sum_{y\in P}\min_{x\in S}
\left\|y-\beta s\mathbf{1}-\hat f(x)\right\|_2.
$$

训练和筛选均无需调用真实目标。返回的 `y_pred` 是代理预测值，只有实际评估才能得到真实前沿上的表现。

## SVH-PSL

[AAAI 2025 论文](https://ojs.aaai.org/index.php/AAAI/article/view/34167) · [作者实现](https://github.com/nguyenduc810/SVH-PSL) · [更新公式](../libmoon/solver/psl/svh.py) · [黑盒求解器](../libmoon/solver/psl/svh_psl.py) · [示例](../examples/svh_psl.py)

SVH-PSL 让同一批偏好的解彼此影响。设 $r_i$ 是从单纯形采样的权重，超网络输出决策 $x_i=h_\theta(r_i)$。黑盒模式在每轮开始时用已观测数据拟合各目标的高斯过程，网络训练使用归一化目标的置信下界 $F_{ij}=\mu_j(x_i)-0.1s_j(x_i)$。切比雪夫标量化选出当前影响最大的目标 $a_i$。

$$
g_i=\max_j r_{ij}\lvert F_{ij}-z_j\rvert,\qquad
a_i\in\arg\max_j r_{ij}\lvert F_{ij}-z_j\rvert .
$$

局部核只比较第 $a_i$ 个目标。每个目标的带宽 $c_a$ 取该列不同样本对之间绝对距离的中位数。若为零，先用该列最大距离，再以机器精度兜底。带宽不参与反向传播。

$$
K_{ij}=\exp\left(-\frac{(F_{i,a_i}-F_{j,a_i})^2}{2c_{a_i}^2}\right).
$$

实现沿用[作者代码的梯度聚合方向](https://github.com/nguyenduc810/SVH-PSL/blob/main/SVGD/moosvgd.py)。对 $B$ 个样本，令 $\mathrm{sg}$ 表示停止梯度。用以下标量构造一次反向传播所需的梯度。

$$
\mathcal L_{\mathrm{step}}=
\frac{1}{B^2}\sum_{i=1}^{B}\sum_{j=1}^{B}
\left[\mathrm{sg}(K_{ij})g_j+\alpha K_{ij}\right].
$$

第一项用核权重汇总各偏好的下降方向。第二项通过降低相似度让邻近的解分开。默认 $\alpha=0.1$，取自论文实验设置。`local_kernel=False` 可以改用所有目标上的欧氏距离。`training_losses` 记录的是构造更新的标量，判断前沿质量可查看真实观测的 `hv`。

### 黑盒评估

安装 `libmoon[mobo-modern]` 后运行 `python examples/svh_psl.py --full`。示例在二维 VLMOP2 上从 20 个单位立方体初始点出发，每轮训练 300 步，从 200 个候选中依次选择预计超体积增量最大的 5 个，进行 20 轮，共 120 次真实评估。省略 `--full` 可运行 30 次评估的快速示例。

`SVHPSLSolver.solve()` 返回实际决策 `x`、观测 `y` 和按累计评估次数索引的 `hv`。`predict(preferences)` 用最后一轮的网络输出原问题坐标下的决策，不会查询真实目标。新一轮需要选择的点数超过剩余预算时，只评估剩余数量。

### 可微目标

下面是 LibMOON 的直接训练扩展。它以真实可微目标代替高斯过程置信下界，直接对网络反向传播。默认理想点为零。若目标可能为负，建议通过 `svh_ideal` 指定各目标的下界。

```python
import torch
from libmoon.solver.psl.core_psl import BasePSLSolver
from libmoon.util import get_problem

p = get_problem("VLMOP2", n_var=2)
solver = BasePSLSolver(p, solver_name="svh_psl", device="cpu",
                       batch_size=32, epoch=300, svh_alpha=0.1, svh_local=True)
model, history = solver.solve()
with torch.no_grad():
    x = model(torch.tensor([[0.1, 0.9], [0.5, 0.5], [0.9, 0.1]]))
    print(p.evaluate(x))
```

### 断点续训

在 [ConditionalPSLWorkflow](../libmoon/solver/psl/workflow.py) 中设置 `rule="svh_psl"`。检查点保存网络参数、Adam 状态、偏好采样器状态及 SVH 配置。下面两条命令依次训练 100 步和续训 200 步，输出目录须为新目录。

```bash
python examples/conditional_psl_workflow.py --rule svh_psl --updates 100 --output run-100
python examples/conditional_psl_workflow.py --rule svh_psl --updates 200 --checkpoint run-100/checkpoint.pt --output run-300
```

## PaLoRA

[Dimitriadis 等，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/384c7fe3f5c377efb5f9d1282ae98b81-Abstract-Conference.html) · [示例](../examples/palora.py)

在共享层 $W$ 上为每个任务训练秩为 $r$ 的适配器。给定偏好 $\lambda$，前向使用

$$
W(\lambda)=W+\frac{\alpha}{r}\sum_j\lambda_j A_j B_j .
$$

`PaLoRA` 包装线性层和二维卷积层，保留共享参数原有的可训练状态。`palora_preferences` 将网格权重的各分量提升到 $t/Q$ 次方后重新归一化，训练进度 $t$ 从 0 增至 1。`training_loss` 对不同偏好的加权损失求和。

## PHN-HVVS

[Chen 等，ICML 2025](https://proceedings.mlr.press/v267/chen25br.html) · [共享网络与独立解示例](../examples/psl_methods.py)

`voronoi_preferences` 在双目标线段上分层采样。更多目标时用蒙特卡洛估计 Voronoi 单元大小，通过选择、交叉、变异减小各单元样本数的方差，再从各单元抽取偏好。设 $d_i=F(x_i)-r_i$，论文式 13–14 给出

$$
L=-\mathrm{HV}(F(X);z)+\lambda\sum_i
\left\|d_i-\frac{\mathbf 1^\top d_i}{m}\mathbf 1\right\|_2 .
$$

`phn_hvvs_loss` 计算最小化目标的精确超体积，适合少量目标和小批次。令 $x_i=h_\theta(r_i)$ 就能训练超网络。直接优化各行 $x_i$ 是有限解集扩展，此时没有可供新偏好查询的网络。

## Neural-ES

[Lu 等，NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/fa7b618cb7f8b35ba06e9418c2cd1c1c-Abstract-Conference.html) · [示例](../examples/psl_methods.py)

`NeuralES` 使用 GRU 读取偏好和已采样的决策块，预测每一块的均值、尺度和秩一校正向量。

$$
x_i=m_i+\sigma_i(z_i+u_i v_i),\quad z_i\sim\mathcal N(0,I),\quad u_i\sim\mathcal N(0,1).
$$

每个偏好独立排序，按 $w_j=\log(\lfloor\lambda/2\rfloor+1/2)-\log j$ 加权论文式 11 的自然梯度。`evolution_loss` 返回用于反向传播的代理标量。每次训练使用 $N\lambda$ 次黑盒评估，无需对目标求导。推理使用条件均值，提供上下界时用 sigmoid 映射到箱内。

## MOSEL

[Celik 等，NeurIPS 2026](https://arxiv.org/abs/2610.06397) · [示例](../examples/psl_methods.py)

`MOSEL` 对一个批次采样一个 Dirichlet 偏好 $r$，将特征和偏好送入对齐网络。对同一标量损失执行一次反向传播。

$$
L=s(F(g_\phi(f_\theta(x),r)),r),\quad
\phi^+=\phi-\eta_\phi\nabla_\phi L,\quad
\theta^+=\theta-\eta_\theta\nabla_\theta L,\quad 0<\eta_\phi<\eta_\theta.
$$

`parameter_groups` 为对齐网络设置较低的学习率。`training_loss` 默认使用加权和，也可通过 `scalarize` 指定其他规则。
