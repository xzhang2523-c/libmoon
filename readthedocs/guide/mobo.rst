.. _bayesian-optimization-and-smog:

Multi-objective Bayesian optimization (MOBO) in Python
======================================================

.. meta::
   :description: Run DirHV-EGO on VLMOP2 with a budget of 12 evaluations, resume from a checkpoint and compare eight convergence curves across four MOBO benchmarks.

Use multi-objective Bayesian optimization (MOBO) when you can evaluate
a limited number of new designs. Each target call returns a vector of
minimization losses. Count the initial design, duplicates and failed
attempts against the budget.

.. rst-class:: moon-links

`MOBO code on GitHub <https://github.com/xzhang2523-c/libmoon/blob/main/examples/mobo_bounded_workflow.py>`__
:doc:`Install with mobo-modern <../start/Installation>`
:doc:`Compare convergence curves <../results/mobo>`

Start and resume a small search
-------------------------------

Install the ``mobo-modern`` extra and run the commands from the repository
root. On VLMOP2, DirHV-EGO spends six evaluations on the initial design
and two on the first batch. The resumed run has four evaluations left.

.. code-block:: bash

   python -I examples/mobo_bounded_workflow.py --method dirhvego \
       --initial 6 --budget 12 --batch 2 --stop-after 8 --output build/bo-a
   python -I examples/mobo_bounded_workflow.py \
       --resume build/bo-a/checkpoint.json --output build/bo-b

Preserve the checkpoint and its query journal together. Resume keeps the
original budget. It does not charge a second initial design.

Compare acquisitions on one design
----------------------------------

Use ``run_mobo`` from ``libmoon.solver.mobo.unified_workflow``. Supply
a common unit-cube ``initial_design`` and physical bounds. Your callback
receives physical coordinates. Keep the objective order and reference
point fixed. Read ``charged``, ``failed`` and ``primary_hv`` together.

* :doc:`JES <../catalog/methods/jes>` (``jes``) uses BoTorch to select a
  batch that reduces uncertainty about the Pareto set and front. The
  hypervolume reference is only used to score observed designs. To match
  the benchmark, set ``solver_options={"estimation_type": "LB2"}``.
* ``stage_bo`` targets gaps on a sampled front using constrained expected
  improvement. A batch of one gives sequential STAGE-BO.
* ``mocobo`` selects a small set using expected coverage improvement.
  Set ``solver_options={"k": 2}`` for two designs with three or more objectives.
  Both the initial design and the batch must have at least two rows in this case.
  The result's ``cover`` contains the row indices and loss.
* ``mobo_osd`` searches along multiple directions with independent Matérn GPs.
* ``sobol`` provides a value-only baseline.
* ``dirhvego``, ``psldirhvei`` and ``pslmobo`` expose the inherited methods.
* ``qlogehvi``, ``qlognparego`` and ``smog`` require ``mobo-modern``.

Batch selection with MOBO-OSD
-----------------------------

Run one adaptive batch after 20 Sobol points with the
:doc:`MOBO-OSD example <../catalog/examples/mobo_osd>`.

.. code-block:: bash

   python -I examples/mobo_osd.py --budget 24 --output build/osd

Set ``solver_options={"n_beta": 20, "delta": 1.96}`` in ``run_mobo`` to
control the number of search lines and the confidence width. Each batch
records the feasible directions, patch choices and any fallback draws in
``result.json``. See the :doc:`hypervolume gaps <../results/mobo>`.

Transfer from earlier tasks
---------------------------

The :doc:`SMOG example <../catalog/examples/smog>`
uses three related source tasks and six target evaluations.

.. code-block:: bash

   python -I examples/smog.py

Pass each source as a dictionary with ``unit_x`` and ``y`` inside
``solver_options["meta_tasks"]``. Source tasks must share input coordinates,
objective order and compatible loss units. They consume no target queries,
but their observations are saved in the run files.

See :doc:`../results/mobo` for the four-problem comparison, including the
effect of changing the hypervolume reference point.
