Many-objective problems
=======================

Use ``ManyObjective`` for DTLZ1–4 or MaF1 with three or more objectives.
For ``m`` objectives the default decision dimension is ``m + 4`` for
DTLZ1 and ``m + 9`` for the other families.

.. code-block:: python

   import torch
   from libmoon.problem import ManyObjective

   problem = ManyObjective("DTLZ2", n_obj=10)
   x = torch.full((8, problem.n_var), 0.4, requires_grad=True)
   y = problem.evaluate(x)
   y.mean().backward()
   assert x.shape == (8, 19) and y.shape == (8, 10)
   assert torch.isfinite(x.grad).all()
   front = problem.get_pf(n_points=256, seed=0)
   assert front.shape == (256, 10)

The analytical front sample includes each extreme point, so request at
least as many rows as objectives. DTLZ2–4 use the positive orthant of the
unit sphere. DTLZ1 uses a simplex scaled by one half. MaF1 takes the
coordinate-wise complement of a simplex.

Run a five-objective check
--------------------------

.. code-block:: bash

   python -I examples/many_objective_workflow.py --objectives 5 --device cpu --output build/five.npz
   python -I examples/many_objective_workflow.py --verify build/five.npz

This tutorial accepts three or five objectives. It sets ``n_var = m + 4``
explicitly for DTLZ2, uses eight solutions and verifies their hypervolume
by inclusion–exclusion. The cost grows exponentially in the number of
points. Use a common dimension and reference point when comparing scores.

See :doc:`../apis/Libmoon_problem` for the different defaults of the
factory and direct constructors.
