libmoon.solver
==============

Select a method by its inputs and return type. The quick reference below
covers the main workflows. See :doc:`../guide/Framework` for the decision
criteria and :doc:`../start/Installation` for optional dependencies.

Gradient solvers
----------------

Import ``GradAggSolver``, ``EPOSolver``, ``PMGDASolver``,
``MGDAUBSolver``, ``MosTSolver`` and ``SPREADSolver`` from
``libmoon.solver.gradient``.

.. code-block:: text

   GradAggSolver(problem, prefs, step_size=1e-3, n_epoch=500,
                 tol=1e-3, agg_name="LS", folder_name=None,
                 *, record_history=True, hv_ref=None).solve(x_init)

Use finite floating decisions ``(K, n_var)``, preferences
``(K, n_obj)`` and a fixed reference ``(n_obj,)``. Possible aggregation
names include ``LS``, ``Tche``, ``mTche``, ``STche``, ``SmTche``,
``AASF``, ``PNorm``, ``PBI``, ``COSMOS`` and ``invagg``.
See :doc:`../gallery/aggfuns` for their geometry and domains.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - GradAggSolver result
     - Meaning
   * - ``x`` and ``y``
     - NumPy arrays at the same final state. The original input stays unchanged.
   * - ``n_iter``, ``stop_reason``
     - Update count and either ``max_epochs`` or ``step_tolerance``.
   * - ``y_history``, ``hv_history``
     - Pre-update objectives and hypervolume. Check ``history_timing`` for other methods.
   * - ``step_norm_history``
     - Maximum absolute change in a decision coordinate after projection.
   * - ``hv_ref``, ``record_history``
     - The reference used and the recording flag.

Set ``tol=None`` or ``tol=0`` for a fixed budget. A positive tolerance
stops when the projected step is small enough. With ``record_history=False``
the three histories are empty and the stopping rule remains active.

For EPO and PMGDA, ``lp_scaling=True`` is the default. An EPO
``lp_time_limit_ms`` applies to one native linear program. It excludes
Python setup and other iterations. See the
:doc:`numerical policy <../catalog/docs/LP_DEFAULT_POLICY>`.

For a scalar preference on one decision, import ``FOOPSSolver`` from
``libmoon.solver.gradient``. Use ``FOOPSSolver(problem, preference).solve(x_init)``
with one start per row. The result pairs final decisions ``x`` with objectives ``y``.
``aux`` is the last inner iterate. ``gap_history`` contains signed estimates
before each outer update. See the :doc:`FOOPS example <../catalog/examples/foops>`.

Other entry points
------------------

.. list-table::
   :header-rows: 1
   :widths: 43 57

   * - Module
     - Entry points
   * - ``libmoon.solver.gradient.methods``
     - ``GradientCallbackSolver``, ``BoxMGDASolver`` and ``DominanceRefiner``. See :doc:`../develop/add_method`.
   * - ``libmoon.solver.psl.workflow``
     - ``ConditionalPSLWorkflow`` trains one model with ``step()``. Use ``predict``, ``save`` and ``load`` for inference and recovery.
   * - ``libmoon.solver.psl``
     - ``svh_loss`` and ``SVHPSLSolver``. The second entry needs optional Bayesian dependencies.
   * - ``libmoon.solver.online``
     - ``OMDTCH`` and ``AdaOMDTCH`` consume one loss vector per ``step``. See :doc:`../guide/online`.
   * - ``libmoon.solver.offline``
     - ``DOMOO`` and ``OfflineSPREAD`` support ``fit(X, Y).select(count)``. See :doc:`../guide/offline`.
   * - ``libmoon.solver.mobo.unified_workflow``
     - ``run_mobo`` and ``resume_mobo`` track attempted and completed evaluations.
   * - ``libmoon.solver.zeroth_order``
     - ``VectorValueOracle`` and ``ZerothOrderMOO`` count paired probes and reporting queries.
   * - ``libmoon.solver.value_only_ea``
     - ``run_value_only``, ``resume_value_only`` and ``observed_front`` operate on physical-coordinate evaluations.
   * - ``libmoon.solver.morl.gpils_workflow``
     - ``GPILSTraining`` and ``GPILSPredictor`` support training and policy evaluation.

`Solver implementations <https://github.com/xzhang2523-c/libmoon/tree/main/libmoon/solver>`__ ·
:doc:`Runnable examples <../catalog/examples/index>`
