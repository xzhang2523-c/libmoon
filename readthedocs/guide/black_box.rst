Value-only and zeroth-order search
==================================

When a simulator returns losses without derivatives, you can estimate
a gradient from paired probes or use a population search. For either
method, compare the number of evaluated vectors, including probes.

Count the cost of an update
---------------------------

This example uses linear scalarization and eight random directions. Each
update needs sixteen paired probes and one evaluation of the new iterate.
Ten updates plus the initial point cost **171 vector queries**.

.. code-block:: bash

   python -I examples/zeroth_order_workflow.py --method ls \
       --directions 8 --updates 10 --query-budget 171 --output build/es.json
   python -I examples/zeroth_order_workflow.py --verify build/es.json

Check ``vector_queries``, ``search_vector_queries`` and
``reporting_vector_queries``. The verifier recomputes the eleven stored
iterates separately. Use ``--method mgda`` for a new run that combines
the estimated gradients by multi-gradient descent.

The probes can fall outside a box even when each iterate is projected
back into it. This example uses a globally defined quadratic. Use a
bounded search when a simulator cannot evaluate exterior points.

Multi-objective evolutionary algorithms
---------------------------------------

Choose from :doc:`13 evolutionary algorithms <../catalog/docs/MOEA_CATALOG>`.
Set ``backend="libmoon"`` for native search or ``backend="pymoo"`` for pymoo (default).
Use a common evaluation budget and initial population for comparisons.
When using pymoo, cite `Blank and Deb (2020) <https://doi.org/10.1109/ACCESS.2020.2990567>`_
and the original method paper.
The :doc:`MOEA comparison <../catalog/results/moea/README>` reports five seeds
on two- and three-objective problems.

.. code-block:: python

   from libmoon.solver.zeroth_order import solve_moea
   from libmoon.util import get_problem

   problem = get_problem("VLMOP2", n_var=10)
   result = solve_moea(problem, "smsemoa", population_size=45,
                       budget=1800, seed=0, reference=[1., 1.])

Search within a box
-------------------

Install ``value-only-ea``. The ``libmoon.solver.value_only_ea`` module
provides ``run_value_only``, ``resume_value_only`` and ``observed_front``
for the 13 evolutionary algorithms and Sobol sampling. The callback consumes physical
coordinates and returns one objective row per design. Preserve
``queries.jsonl`` beside the checkpoint to resume a partial batch.

The :doc:`engineering example <../catalog/docs/VALUE_ONLY_EA>`
requires a separate problem implementation and declared objective scales.
See :doc:`../results/overview` for the difference between a query archive
and the last set of iterates.
