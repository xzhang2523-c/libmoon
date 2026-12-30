Choose a solver
===============

Start with the information available at the next decision. If you have
past measurements, first establish whether the optimizer can request
more. This distinction changes both the method and what its output means.

.. list-table::
   :header-rows: 1
   :widths: 35 35 30

   * - What you have
     - Where to start
     - What to inspect
   * - Differentiable losses and a fixed number of designs
     - :doc:`finite`
     - Decisions, losses and evaluation counts
   * - Many preferences to serve after training
     - :doc:`psl`
     - A conditional model and predictions
   * - A differentiable loss vector at each round
     - :doc:`online`
     - Live parameters and the averaged decision
   * - Recorded measurements with no new calls
     - :doc:`offline`
     - Candidate designs and predicted losses
   * - Expensive calls with a small budget
     - :doc:`mobo`
     - Charged queries and observed hypervolume
   * - A function that returns values without gradients
     - :doc:`black_box`
     - Query history and final candidates
   * - A network with several task heads
     - :doc:`learning`
     - Losses by task
   * - A control environment with vector rewards
     - :doc:`morl`
     - Episode returns and interaction counts

A common data layout
--------------------

For ``K`` designs, ``n`` variables and ``m`` objectives, arrange decisions
in a ``(K, n)`` matrix. Evaluation produces ``(K, m)``. When a solver
assigns one preference to each row, preferences also have shape ``(K, m)``.
The reference point for hypervolume has shape ``(m,)``.

For three or more objectives, see :doc:`many`. For a custom gradient
rule, see :doc:`../develop/add_method`. The
:doc:`workflow inventory <../catalog/docs/SUPPORTED_USER_WORKFLOWS>`
lists optional packages and the state saved by each workflow.
