# 同一个自定义问题：LibMOON 与 pymoo 的使用流程

2026-09-26。已执行的接口案例，用来说明用户如何定义问题、求解和保存结果。它不是匹配预算的算法性能实验，也没有收集外部用户的易用性评价。

## 共同任务与实际执行

定义两个目标 `f1=1+(u-1)^2+v^2`、`f2=1+(u+1)^2+v^2`，边界为 `[-2,2]^2`，获得 16 个候选解，保存决策和目标数组，再在另一个进程中用展开后的公式重算目标值和检查边界。

[完整示例](../examples/cross_library_problem_workflow.py)已经从仓库外运行，使用已安装的本地 LibMOON 候选包、pymoo 0.6.2、Torch 2.6 CPU、NumPy 1.26.4、float64。求解进程和独立核对进程均正常退出。两边的 16 行目标值都通过数值核对，解均有限且满足边界。安装版本身份见干净安装记录（历史材料未随本快照提供）；本地包仍标记 0.2.2，不代表已发布新版本。

## 用户要提供什么

| 环节 | 本例的 LibMOON 路径 | 本例的 pymoo 路径 |
| --- | --- | --- |
| 定义问题 | 继承 `BaseMOP`，提供 Torch 目标函数；本例也提供 NumPy 目标函数 | 继承 `Problem`，在 `_evaluate` 中写入 `out['F']` |
| 提供优化规则 | 外部回调接收各目标 Jacobian，返回加权梯度；复用 Adam 与边界投影 | 使用内置 `NSGA2` 的种群演化，不接收本例的梯度回调 |
| 提供偏好 | 16 个标量化权重，明确声明含义 | 本例 NSGA-II 无需提供偏好 |
| 设置初值与运行 | 显式 Tensor 初值，80 次更新 | 相同初值数组作为 sampling，80 代 |
| 取结果 | 字典中的 `x/y` | `result.pop.get('X'/'F')`，保留整个最终种群 |
| 保存与复核 | 两边都由示例保存 NPZ，并独立重算最终目标值 | 同左 |

这里使用整个 pymoo 最终种群，使保留的输出规模明确。pymoo 的最优解集合 `result.X/F` 与整个种群是不同输出，不能混称。接口依据来自官方[问题定义](https://pymoo.org/interface/problem.html)、[NSGA-II](https://pymoo.org/algorithms/moo/nsga2.html)和[结果对象](https://pymoo.org/interface/result.html)文档。

两边都无需修改库内部注册表即可定义这个问题。LibMOON 的回调入口把自定义梯度组合接入现有优化循环，适合此类梯度方法试验；本例没有实现 pymoo 的自定义梯度算法，因此不据此判断后者不能扩展梯度方法。pymoo 的自动微分与 GPU 问题评估能力另见软件资料对照。

80 次梯度更新和 80 代演化不是相同计算预算。这里没有计时、HV/IGD 排名或统计优劣结论，也不能把一个凸二目标案例外推到复杂工程或网络任务。LibMOON 的普通加权和任务可以直接使用 `GradAggSolver`；此处使用回调是为了展示用户自定义规则。

## 复现

在安装好依赖的环境中运行；输出目录必须不存在，避免覆盖原记录。

```sh
python examples/cross_library_problem_workflow.py --output build/results/cross-library
python examples/cross_library_problem_workflow.py --verify build/results/cross-library/solutions.npz
```

实际验证使用复制到仓库外的脚本及 `python -I`，导入来源确认是环境中的 site-packages。没有新增依赖，也没有使用 GPU。示例、原始数组、版本、哈希及日志见验证目录（历史材料未随本快照提供）。

对论文的直接用途：可以展示具体接口与可执行任务，将软件比较从功能标签推进到真实操作。若要论证易用性优势，还需要匹配的扩展任务、外部使用反馈或更系统的流程评价。
