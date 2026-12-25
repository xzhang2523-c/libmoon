Pareto sets, fronts and preferences
===================================

Suppose a design must minimize both mass and cost. Design A costs less
than B but weighs more. Neither dominates the other. If C costs as much
as B and weighs less, C dominates B.

A decision is Pareto optimal when no feasible alternative improves one
objective without making another worse. The **Pareto set** contains such
decisions. The **Pareto front** contains their objective vectors. A solver
can identify nondominated rows among its samples while better unobserved
decisions still exist.

What does a preference mean?
----------------------------

For objective values ``(2, 5)`` and a preference ``(0.8, 0.2)``, three
scalarizations with reference zero give different scores.

.. list-table::
   :header-rows: 1

   * - Rule
     - Calculation
     - Score
   * - Linear scalarization (``LS``)
     - ``0.8 × 2 + 0.2 × 5``
     - 2.6
   * - Tchebycheff (``Tche``)
     - ``max(0.8 × 2, 0.2 × 5)``
     - 1.6
   * - Modified Tchebycheff (``mTche``)
     - ``max(2 / 0.8, 5 / 0.2)``
     - 25

With a **target ray**, the same pair specifies a direction in objective
space. A vector proportional to ``(0.8, 0.2)`` has a first objective four
times its second. EPO and PMGDA use ray information. A large linear weight
on the first loss instead makes that loss expensive.

Keep the order of preference rows when reporting angular error. For
methods without assigned rays, compare coverage and convergence directly.
See :doc:`../gallery/aggfuns` and :doc:`../apis/Libmoon_metric`.
