Read the benchmark results
==========================

The recorded studies use different budgets, objectives and evaluation
units. Start with the quantity the experiment measures. The
`results directory <https://github.com/xzhang2523-c/libmoon/tree/main/results>`__
contains the underlying reports and reproduction instructions.

Search history or final decisions?
----------------------------------

.. figure:: ../../results/zero-order/figures/fronts.png
   :width: 100%
   :alt: Seed 0 nondominated queries above the eight final iterates for ES-LS and ES-MGDA on four problems.

   The upper row keeps nondominated observations, including probes.
   The lower row retains the eight terminal iterates of each optimizer.

On VLMOP2, the mean archive hypervolumes for ES-LS and ES-MGDA were
0.26216 and 0.26018. Scoring only their final iterates gave 0.05006
and 0.17896. The methods used 5,448 evaluations per seed, five seeds
and reference (1, 1). The choice of returned set changes the ranking.
See the `zeroth-order report <https://github.com/xzhang2523-c/libmoon/tree/main/results/zero-order>`__.

The :doc:`mobo` comparison uses 200 evaluations and a different initial
design. Compare its acquisition methods at the same evaluation count.

Learning a preference map
-------------------------

.. figure:: ../../results/PSL/figures/mapping.png
   :width: 100%
   :alt: Twenty input preferences connected to HyperNet and LORPMAN mean losses on two image tasks and VLMOP1.

   Each point averages the same preference across six trained models.
   The scaled input vectors serve as visual guides.

The `learning report <https://github.com/xzhang2523-c/libmoon/tree/main/results/PSL>`__
compares HyperNet and LORPMAN. For a separate comparison on a synthetic
front, see :doc:`../gallery/pareto`.

Task losses and policy returns
------------------------------

* The `multi-task report <https://github.com/xzhang2523-c/libmoon/tree/main/results/mtl>`__
  compares ten methods on Adult, Credit, COMPAS, MultiMNIST and
  Multi-Fashion-MNIST. Both plotted losses are minimized. For tabular
  tasks the second loss is a relaxed fairness objective.
* The `control report <https://github.com/xzhang2523-c/libmoon/tree/main/results/morl>`__
  maximizes both undiscounted returns, with the origin as hypervolume
  reference. On MO-HalfCheetah, PMGDA had the largest mean hypervolume
  and mTche had the smallest mean angle error. The two scores measure
  different properties.

.. figure:: ../../results/morl/figures/returns.png
   :width: 100%
   :alt: Return pairs for LS, mTche and PMGDA on MO-Ant and MO-HalfCheetah with six requested directions.

   Error bars show one sample standard deviation over six training seeds.

Check the bundled records
-------------------------

From the repository root, run the aggregate checks with the Python
standard library.

.. code-block:: bash

   python -I scripts/verify_results.py

The script checks the bundled evaluation records, including incomplete
trials. For the individual MOBO and zeroth-order curves use their
linked reproduction instructions and raw archives.
