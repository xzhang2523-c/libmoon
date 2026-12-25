VLMOP2 solutions and learned fronts
===================================

How much of the front do the returned decisions cover? In both figures
the red curve is the analytical Pareto front. Both axes show losses
to minimize. The panels show seed 0. The linked tables summarize seeds
0 through 4.

Eight optimized decisions
-------------------------

.. figure:: ../../docs/figures/vlmop2/pareto-solutions.png
   :width: 100%
   :alt: VLMOP2 finite-set solutions with eight black points per solver and the analytical front in red.

   The dashed lines show the input directions. PMGDA tracks the rays
   closely. Linear scalarization places many solutions near the ends.

The finite-set experiment uses ten variables, 500 updates and a step
size of 0.01. The initial designs are uniform on the interval
[−0.25, 0.25] in each coordinate. See the
:download:`five-seed solver table <../../docs/figures/vlmop2/solver-metrics.png>`.

Twenty predictions per model
----------------------------

.. figure:: ../../docs/figures/vlmop2/psl-solutions.png
   :width: 100%
   :alt: Six conditional models evaluated at twenty preferences each, with input preferences linked to predicted objective pairs.

   Each thin segment connects an input preference, scaled by 0.4 for
   display, to the objective pair at the predicted design.

Each model trains for 3,000 Adam steps with batch size 128 and learning
rate 0.001. EPO and PMGDA both reach mean hypervolume 0.319. Agg-LS
spans nearly the full objective range but leaves a central gap and
reaches 0.044. See the
:download:`five-seed learning table <../../docs/figures/vlmop2/psl-metrics.png>`.

Both experiments use reference (1, 1) and report population standard
deviations. They differ in the number of returned points and the training
budget. Compare methods within each table. The learning table scales
spacing and sparsity by 100, while the finite-set table uses raw values.

`Experimental settings and formulas <https://github.com/xzhang2523-c/libmoon#metric-formulas>`__ ·
`Pareto set learning report <https://github.com/xzhang2523-c/libmoon/tree/main/results/PSL>`__
