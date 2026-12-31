MOBO benchmark results
======================

.. meta::
   :description: Compare eight MOBO convergence curves over 200 evaluations on ZDT1, RE21, VLMOP1 and VLMOP2. Download hypervolume gaps for five paired seeds.

For the eight-curve comparison, see `Log HV difference`_ or
`open the data and reproduction scripts on GitHub <https://github.com/xzhang2523-c/libmoon/tree/main/results/mobo>`__.
To start a smaller search, try the :doc:`12-evaluation example <../guide/mobo>`.

Original three-method comparison
--------------------------------

How much hypervolume can a multi-objective Bayesian optimizer reach in
200 function evaluations? This reproduction of `LibMOON Figure 7
<https://arxiv.org/pdf/2409.02969#page=10>`_ compares **DirHV-EGO**,
**PSL-DirHV-EI** and **PSL-MOBO** on four problems over five paired seeds.

With the original code's reference point, **DirHV-EGO** had the highest
final mean on ZDT1 and RE21. **PSL-MOBO** led on VLMOP1 and VLMOP2.
The choice of reference point changes the ranking on VLMOP2.

Log HV difference
-----------------

.. figure:: ../../results/mobo/figures/log-hv-difference.png
   :alt: Mean gap to the continuous front on four problems across five paired seeds.

   Lower is better. The log axis shows the mean gap at each batch.
   Shading covers one standard error across five seeds.

With reference (1.2, 1.2), MOBO-OSD finished closest to the continuous
front on ZDT1 and VLMOP2. DirHV-EGO led on RE21 and PSL-MOBO on VLMOP1.
The two PSL-DirHV-EI curves separate the original and Plus updates.
JES (dark hexagons) used the diagonal entropy bound (LB2). Its mean
gap stayed above 0.01 on all four problems through 200 evaluations.
STAGE-BO was first to reach a mean gap below 0.01 on RE21 (88 evaluations).
MOCOBO uses one center here because each problem has two objectives
and the cover size must be smaller. This reduces the cover loss to a sum.
We compute HV over all evaluated designs.

:download:`Vector plot (PDF) <../../results/mobo/figures/log-hv-difference.pdf>` ·
:download:`Gaps by seed (CSV) <../../results/mobo/data/log-hv-difference.csv>` ·
:download:`JES observations (NPZ) <../../results/mobo/data/jes-runs.npz>`

Hypervolume over the evaluation budget
--------------------------------------

The `original metric implementation
<https://github.com/xzhang2523/LibMOON/blob/b43d8252ec0deba940786dc7fdbb05d1728b467c/libmoon/metrics/metrics.py>`_
uses **(1, 1)** for these problems. Higher hypervolume (HV) is better.
Each step shows the mean HV after a complete batch. Shading spans one
sample standard deviation across seeds 0–4.

.. figure:: ../../results/mobo/figures/hv-source.png
   :alt: Mean hypervolume versus evaluations for ZDT1, RE21, VLMOP1 and VLMOP2 using reference (1, 1).
   :width: 100%

   On VLMOP2, DirHV-EGO led at 137 evaluations, with 0.3199 HV against
   0.3021 for PSL-MOBO. By evaluation 200, PSL-MOBO led by 0.00232.

:download:`Vector plot (PDF) <../../results/mobo/figures/hv-source.pdf>` ·
:download:`All checkpoints (CSV) <../../results/mobo/data/curves.csv>`

**HV at 200 evaluations, reference (1, 1)**

Tables report the mean ± sample standard deviation. Bold marks the
largest mean in each row.

.. list-table::
   :header-rows: 1

   * - Problem
     - DirHV-EGO
     - PSL-DirHV-EI
     - PSL-MOBO
   * - ZDT1
     - **0.66044 ± 0.00061**
     - 0.65830 ± 0.00024
     - 0.65965 ± 0.00212
   * - RE21
     - **0.83790 ± 0.00002**
     - 0.83269 ± 0.00023
     - 0.83412 ± 0.00042
   * - VLMOP1
     - 0.82934 ± 0.00021
     - 0.82750 ± 0.00014
     - **0.83037 ± 0.00005**
   * - VLMOP2
     - 0.33313 ± 0.00037
     - 0.32775 ± 0.00131
     - **0.33545 ± 0.00043**

Using the paper's reference point
---------------------------------

The Figure 7 caption specifies **(1.2, 1.2)**. We scored the same
objective vectors again with this reference. DirHV-EGO now leads on
VLMOP2 by 0.00033 HV. This difference is smaller than the sample
standard deviation of PSL-MOBO on this problem.

.. figure:: ../../results/mobo/figures/hv-caption.png
   :alt: The same three methods and evaluation histories scored using the reference in the paper caption.
   :width: 100%

   The reference point determines the outer corner of the area measured
   by HV. Changing it leaves the queried points unchanged.

:download:`Vector plot (PDF) <../../results/mobo/figures/hv-caption.pdf>` ·
:download:`Final results for both references (CSV) <../../results/mobo/data/final.csv>`

**HV at 200 evaluations, reference (1.2, 1.2)**

.. list-table::
   :header-rows: 1

   * - Problem
     - DirHV-EGO
     - PSL-DirHV-EI
     - PSL-MOBO
   * - ZDT1
     - **1.10031 ± 0.00072**
     - 1.09830 ± 0.00024
     - 1.09401 ± 0.00421
   * - RE21
     - **1.27790 ± 0.00002**
     - 1.27269 ± 0.00023
     - 1.27237 ± 0.00062
   * - VLMOP1
     - 1.26926 ± 0.00019
     - 1.26750 ± 0.00014
     - **1.27023 ± 0.00006**
   * - VLMOP2
     - **0.77236 ± 0.00024**
     - 0.76772 ± 0.00131
     - 0.77203 ± 0.00115

Which PSL-DirHV-EI update was used?
-----------------------------------

The orange curve uses the `original training update
<https://github.com/xzhang2523/LibMOON/blob/b43d8252ec0deba940786dc7fdbb05d1728b467c/libmoon/solver/mobo/methods/psldirhvei_solver.py>`_.
We ran 20 additional trials with the LibMOON+ update, holding the initial
design, training budget and candidate scoring fixed. Both variants score
candidates with the product of the two marginal expected improvements
:math:`e_1` and :math:`e_2`. Their training gradients differ.

* **Original** differentiates :math:`(e_1^2 + e_2^2)/2`.
* **LibMOON+** differentiates :math:`e_1 e_2` using the product rule.

.. figure:: ../../results/mobo/figures/updates.png
   :alt: The original update improves on all tasks. The Plus update stalls on ZDT1 and RE21.
   :width: 100%

   The Plus runs ended with zero HV on ZDT1. On RE21 they retained the
   initial HV in all five seeds.

**PSL-DirHV-EI at 200 evaluations, reference (1.2, 1.2)**

.. list-table::
   :header-rows: 1

   * - Problem
     - Original update
     - Plus update
   * - ZDT1
     - **1.09830 ± 0.00024**
     - 0.00000 ± 0.00000
   * - RE21
     - **1.27269 ± 0.00023**
     - 1.03699 ± 0.04546
   * - VLMOP1
     - **1.26750 ± 0.00014**
     - 1.25153 ± 0.00345
   * - VLMOP2
     - **0.76772 ± 0.00131**
     - 0.74959 ± 0.00396

At the first network update, the Plus gradient with respect to the
candidate decisions was numerically zero for all five ZDT1 seeds and four
RE21 seeds. For the remaining RE21 seed, its largest absolute component
was below :math:`2 \times 10^{-148}`. This helps explain the lack of early
progress on these two problems.

:download:`Update comparison (PDF) <../../results/mobo/figures/updates.pdf>` ·
:download:`First-step gradients (CSV) <../../results/mobo/data/first-step.csv>`

Experiment settings and data
----------------------------

* **Budget.** One function evaluation (FE) returns both minimized
  objectives. Each seed starts all methods from the same Latin hypercube
  of :math:`11n-1` points for :math:`n` decision variables. The initial
  design counts towards the 200 FE.
* **Dimensions.** ZDT1, VLMOP1 and VLMOP2 have eight variables and
  start at 87 FE. RE21 has four variables and starts at 43 FE. Batches
  contain five points, with a final batch of three or two respectively.
* **Acquisition.** Each round fits a Matérn 5/2 Gaussian process per
  objective. DirHV-EGO uses 200 directions and 50 MOEA/D generations.
  The PSL methods train a new network with two 256-unit hidden layers
  for 1,000 Adam steps at a learning rate of 0.001. Each step uses ten
  preferences. Each round scores 1,000 candidates. PSL-MOBO uses a
  lower confidence bound coefficient of 0.1.
* **Validation.** All 16,000 objective pairs were verified by evaluating
  the saved decision vectors again. L-BFGS issued at least one fitting
  warning in 54 of the 60 main runs and all 20 update checks. Every seed
  is included.

In the downloads, ``PSL-DirHV-EI-upstream`` identifies the original
update and ``PSL-DirHV-EI`` identifies the Plus update. The CSV column
``ref`` gives both coordinates of the diagonal reference point.
The archive contains the decisions (``x``), objectives (``y``), evaluation
counts (``fe``), caption-reference scores (``hv``) and metadata for each run.

:download:`All 80 runs (NPZ) <../../results/mobo/data/runs.npz>` ·
:download:`Versions and fitting warnings (CSV) <../../results/mobo/data/diagnostics.csv>`

To inspect a single evaluation history, download the archive and run

.. code-block:: python

   import numpy as np

   with np.load("runs.npz", allow_pickle=False) as runs:
       key = "ZDT1_DirHV-EGO_0/"
       print(runs[key + "fe"])
       print(runs[key + "hv"])


`Reproduction commands <https://github.com/xzhang2523-c/libmoon/blob/main/results/mobo/reproduction.md>`__ ·
`Current Bayesian workflows <https://github.com/xzhang2523-c/libmoon/tree/main/libmoon/solver/mobo>`__
