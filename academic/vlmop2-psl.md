# 复现 VLMOP2 的 Pareto 集学习结果

[方法手册](README.md) · [算法推导](psl.md) · [首页结果](../README.md#pareto-set-learning-on-vlmop2) · [LibMOON 原文第 8 页](https://papers.nips.cc/paper_files/paper/2024/file/03ce71224741e6596059b8680a62978b-Paper-Datasets_and_Benchmarks_Track.pdf#page=8)

该实验复现论文表 7 与图 4 的方法、统计方式和图形。仓库首页展示实测值。原论文没有随表列出全部训练参数和随机状态，不能保证各列与原文完全一致。

## 运行

在仓库根目录使用 Python 3.12 和一个干净的虚拟环境。训练与计分使用仓库源码。绘图依赖只用于导出和图表测试，不影响常规安装。

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install . pytest reportlab==4.4.9 pypdfium2==5.14.0 Pillow==12.3.0
python -m scripts.vlmop2_psl.train --workers 3
python -m scripts.vlmop2_psl.evaluate
python -m scripts.vlmop2_psl.render
python -m pytest -q tests/test_vlmop2_psl.py
```

三条实验命令都支持 `--output PATH`，默认目录为 `build/vlmop2-psl/`。重跑会更新目录中同名文件。可先用 `python -m scripts.vlmop2_psl.train --methods EPO PMGDA --seeds 0 --workers 1` 单独检查两个方法。正式评估要求全部 30 组数据齐全。只重画时可直接使用已有的 Table7.csv 和 predictions.csv。请只从可信的本地实验加载模型权重。

| 阶段 | 内容与核对 |
|---|---|
| [训练](../scripts/vlmop2_psl/train.py) | runs/ 下每次生成参数文件 .pt、含决策和损失历史的 .npz、含配置和指标的 .json |
| [批量方向](../scripts/vlmop2_psl/directions.py) | 第 1、100、1000、2000、3000 步抽样，与原始 EPOCore 和 PMGDACore 对比实际合成梯度 |
| [评估](../scripts/vlmop2_psl/evaluate.py) | 加载全部权重重算决策与目标，逐列核对九项指标。输出 Table7.csv、by_seed.csv、predictions.csv、comparison.csv 和 verification.json |
| [绘图](../scripts/vlmop2_psl/render.py) | 输出 Figure4、Table7 和 VLMOP2-PSL 的 PNG 与矢量 PDF。字体缺失时回退到 PDF 内置字体 |
| [测试](../tests/test_vlmop2_psl.py) | 双目标分支对照，重复点和支配点，偏好配对，六方法短训练，权重恢复，非正式步数拒绝，图表文件检查 |

## 实验设置

- VLMOP2 有 10 个决策变量，范围为 [−1,1]。6 种方法使用相同的四层网络，隐藏层宽度 256。按种子 0–4 分别固定 Python、NumPy 和 PyTorch。同一种子下检查六种方法的初始网络参数摘要相同。
- 每次训练用 CPU、float32、Adam、3,000 步、学习率 0.001、批大小 128、梯度范数上限 1。每步用 Dirichlet(1,1) 重新采样，不使用真实前沿作为标签。
- 原演示脚本默认评估 50 点。我们根据图中点数及解析前沿对应的 HV、IP、Span 选取 20 个等距偏好，第一分量从 0.01 到 0.99。每次使用最后一步的网络，图固定取种子 0。
- 每次先对 20 对偏好和目标计分，再跨 5 个种子求均值和总体标准差。HV 参考点为 (1,1)，PBI 系数为 5。Spacing 和 Sparsity 乘 100。粗体按未舍入均值选择。详见[九项公式](../README.md#metric-formulas)。
- comparison.csv 的最后一列是实测均值减原表的三位小数均值。原文数据仅用于这一比较。图表使用本地预测和评估值。

首页运行采用 Python 3.12.14、PyTorch 2.6.0+cpu、NumPy 1.26.4、SciPy 1.14.1、pymoo 0.6.2、CVXPY 1.5.4 和 CVXOPT 1.3.3。指标核对使用两条计算路径，方向核对采用抽样。数值库、浮点舍入、操作系统和字体都可能影响跨机器复现。

## 读结果

EPO 与 PMGDA 的平均 HV 分别为 0.319080 和 0.319022，平均夹角分别为 0.336° 和 0.343°。两者平均夹角的差距小于各自跨种子的波动。Agg-LS 的解集中在两端，平均 Span 仍有 0.981，因此要把跨度和 HV 结合起来看。
