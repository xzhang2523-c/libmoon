libmoon.problem and get_problem
===============================

Use ``from libmoon.util import get_problem`` for the factory and
``from libmoon.problem import ManyObjective`` for the many-objective
wrapper. For a batch of ``K`` decisions, ``problem.evaluate(x)`` maps
``(K, n_var)`` to ``(K, n_obj)``. Use a floating PyTorch tensor to
differentiate through a supported objective.

``get_problem(problem_name, n_var=None, *, n_obj=None)``
--------------------------------------------------------

The factory has two paths. Without ``n_obj`` the standard variable-size
problems default to ten decision variables. With an explicit objective
count, DTLZ1–4 and MaF1 can select a dimension based on that count.

.. code-block:: python

   from libmoon.util import get_problem

   default = get_problem("DTLZ2")
   two = get_problem("DTLZ2", n_obj=2)
   many = get_problem("DTLZ2", n_obj=10)
   assert (default.n_var, default.n_obj) == (10, 3)
   assert (two.n_var, two.n_obj) == (10, 2)
   assert (many.n_var, many.n_obj) == (19, 10)

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Factory names
     - Dimensions and options
   * - ``ZDT1``, ``ZDT2``, ``ZDT3``, ``ZDT4``, ``ZDT6``
     - Two objectives. Set ``n_var`` to match the protocol.
   * - ``VLMOP1``, ``VLMOP2``
     - Two objectives. Ten decision variables by default.
   * - ``DTLZ1``, ``DTLZ2``, ``DTLZ3``, ``DTLZ4``, ``MAF1``
     - Three objectives by default. An explicit ``n_obj=2`` selects the underlying class. Larger counts use ``ManyObjective``.
   * - ``ManyObjective``
     - Defaults to DTLZ2 with five objectives and fourteen variables.
   * - ``RE21``, ``RE22``, ``RE23``, ``RE24``, ``RE25``
     - Two objectives and fixed decision counts of 4, 3, 4, 2 and 3.
   * - ``RE31``, ``RE37``, ``RE41``, ``RE42``
     - Fixed decision counts of 3, 4, 7 and 6. The first pair has three objectives, the second four.
   * - ``MOKL``, ``regression``, ``moogaussian``
     - Special constructors. Inspect dimensions and the evaluation domain before solving.

The standard factory path uses case-sensitive names. For example, use
``"MAF1"`` without ``n_obj``. With an explicit count, the family name
is converted to uppercase. The RE constructors set their own dimensions.

``ManyObjective(name="DTLZ2", *, n_obj=5, n_var=None)``
-------------------------------------------------------

This wrapper requires at least three objectives. Its ``get_pf(n_points=100,
seed=0)`` method samples an analytical front and includes all extreme
points. See :doc:`../guide/many` for a differentiable example.

`Factory source <https://github.com/xzhang2523-c/libmoon/blob/main/libmoon/util/problems.py>`__ ·
`ManyObjective source <https://github.com/xzhang2523-c/libmoon/blob/main/libmoon/problem/many_objective.py>`__
