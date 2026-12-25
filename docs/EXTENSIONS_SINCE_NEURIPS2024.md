# LibMOON+ 软件扩展

[NeurIPS 2024 版](https://proceedings.neurips.cc/paper_files/paper/2024/hash/03ce71224741e6596059b8680a62978b-Abstract-Datasets_and_Benchmarks_Track.html)已提供梯度多目标优化、Pareto 集合学习和多目标贝叶斯优化。下表列出扩展版可直接使用的功能。各方法沿用已有算法，新增工作集中在适配、计费、保存、恢复与独立评价。

| 范围 | 用户可以完成的操作 | 入口 |
|---|---|---|
| 条件 PSL | 在已有 LS、Tche、EPO 和 PMGDA 工作流之外使用 HVPSL 的 HV1 和 HV2，恢复模型及采样器状态 | [条件模型](INHERITED_PSL_MOBO_WORKFLOWS.md) · [图像模型](MULTIMNIST_CONDITIONAL_PSL.md) |
| MOBO | 调用 BoTorch 的 qLogEHVI 和 qLogNParEGO，共享初值，记录每次尝试并从批次边界恢复 | [查询与恢复](MOBO_BOUNDED_WORKFLOW.md) |
| 多目标连续控制 | 在七种环境中训练 PG-MORL、MORL/D 和 CAPQL，重载策略并分别读取各阶段交互数 | [控制算法](MORL_BASELINES.md) |
| 连续动作 GPI-LS | 执行线性支持选择，恢复迭代边界状态，在 CPU 上预测和评价。HalfCheetah-v2、Hopper-v3、Swimmer-v2 和 Walker2d-v2 各有三条验收记录 | [GPI-LS](GPI_LS_WORKFLOW.md) |
| 函数值优化 | 用 pymoo 的 NSGA-II 或已有的 MOEA/D 调用用户函数，记录查询，恢复剩余批次，读取观测前沿 | [函数值工作流](VALUE_ONLY_EA.md) |
| 自定义问题与网络 | 将用户的目标、梯度回调、模型和损失接入已有求解器 | [问题扩展](EXTENDING_LIBMOON.md) · [自定义网络](CUSTOM_NEURAL_WORKFLOW.md) |

[安装与工作流](SUPPORTED_USER_WORKFLOWS.md)列出可选依赖。[结果表](EVALUATION_RESULTS.md)标明有正式数据的范围。历史轨迹使用当时实际运行的版本。
