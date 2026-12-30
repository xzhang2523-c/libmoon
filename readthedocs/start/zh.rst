用 Python 和 PyTorch 做多目标优化
====================================

.. meta::
   :description: 用 LibMOON+ 在 CPU 上跑通 ZDT1，读懂决策变量和帕累托前沿，再按任务选择 Pareto 集学习、多目标贝叶斯优化、多目标强化学习或多任务学习示例。

假设你要同时降低一个零件的重量和成本。最轻的方案可能很贵，最便宜的方案又可能太重。
用 LibMOON+ 可以一次给出多组偏好，分别求解，再比较每个方案的两个目标值。

.. rst-class:: moon-links

`在 GitHub 查看 LibMOON+ <https://github.com/xzhang2523-c/libmoon>`__
:doc:`安装环境 <Installation>`
:doc:`查看完整 Python 示例 <Quick_start>`

先跑通一个双目标问题
--------------------

按安装页说明装好仓库自带的 wheel，在仓库根目录运行下面两条命令。
第一条在 CPU 上求解，第二条重新计算目标值，检查保存的结果。

.. code-block:: bash

   python -I examples/synthetic_workflow.py --method tche --device cpu --epochs 30 --output build/first-run/result.npz
   python -I examples/synthetic_workflow.py --verify build/first-run/result.npz

想看每个变量的含义，可以打开 :doc:`ZDT1 的三组偏好示例 <Quick_start>` 。
矩阵 ``x`` 的每一行是一组决策变量，``y`` 的同一行是该方案的两个目标值，两个目标都越小越好。
把 ``y`` 的两列画成散点图，去掉被其他方案支配的点，就得到这批候选解对帕累托前沿的近似。
30 步适合检查流程，判断收敛还需要和参考前沿比较。

怎样选择算法
------------

* **偏好经常改变**。用 :doc:`帕累托集学习（Pareto set learning） <../guide/psl>`
  训练一个模型。SVH-PSL 示例展示了如何用 20 组偏好生成设计，再画出对应的目标值。
* **每轮都能计算各目标的损失和梯度**。用 :doc:`在线多目标优化（Online MOO） <../guide/online>`
  按固定偏好更新参数。OMD-TCH 对所有已评估的参数取平均，AdaOMD-TCH 只对训练轨迹中的非支配参数做加权平均。
* **每次实验都很贵**。用 :doc:`多目标贝叶斯优化（MOBO） <../guide/mobo>`
  决定下一次评估哪个点。示例总预算是 12 次，其中前 6 次用于初始化。
* **策略每一步都有多项奖励**。用 :doc:`多目标强化学习（MORL） <../guide/morl>`
  检查半猎豹环境的速度和能耗奖励。这里要同时最大化两项回报。
* **一个网络同时预测多个任务**。用 :doc:`多任务学习（MTL） <../guide/learning>`
  比较 MGDA 与 FAMO，分别查看三个任务的误差。

需要写实验报告时，可先看 :doc:`指标定义 <../catalog/project/metrics>` 和
:doc:`可复现实验 <../results/overview>` ，确认目标方向、超体积参考点和评估预算一致。
