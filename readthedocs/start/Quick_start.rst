Quick start on CPU
==================

.. meta::
   :description: Solve ZDT1 in Python with three preference vectors and a PyTorch gradient solver. Check the objective values and compute hypervolume on CPU.

Find three candidate decisions for ZDT1. Each decision has five coordinates
in the unit box. Both objectives are minimized. Run this example after
:doc:`Installation`. It uses no external data.

.. code-block:: python

   import numpy as np
   import torch
   from libmoon.util import get_problem
   from libmoon.solver.gradient import GradAggSolver
   from libmoon.metrics import compute_hv

   problem = get_problem("ZDT1", n_var=5)
   weights = torch.tensor([[0.2, 0.8], [0.5, 0.5], [0.8, 0.2]],
                          dtype=torch.float64)
   start = torch.full((3, 5), 0.5, dtype=torch.float64)
   solver = GradAggSolver(
       problem, weights, agg_name="Tche", n_epoch=30, tol=None,
       step_size=0.01, hv_ref=[1.2, 10.0],
   )
   result = solver.solve(start)
   x, y = result["x"], result["y"]
   assert x.shape == (3, 5) and y.shape == (3, 2)
   np.testing.assert_allclose(problem.evaluate(x), y, atol=1e-10)
   print(y)
   print(result["n_iter"], result["stop_reason"])
   print(compute_hv(y, ref_point=result["hv_ref"]))

Reading the output
------------------

Row ``i`` of ``y`` contains the two losses at ``x[i]``. The three
weight vectors set the relative importance of the losses in a Tchebycheff
maximum. Multiple weights can lead to the same point.

The run should print ``30 max_epochs``. Setting ``tol=None`` uses the full
update budget. Use the returned ``y`` for the final hypervolume. The last
entry in ``y_history`` precedes the last update. Thirty steps demonstrate
the interface and leave convergence open.

Save and verify a run
---------------------

For a file-based example, run these commands from the repository root.
This script starts **five** solutions with its own initialization. Choose
a fresh output path to protect any previous run.

.. code-block:: bash

   python -I examples/synthetic_workflow.py --method tche --device cpu --epochs 30 --output build/first/result.npz
   python -I examples/synthetic_workflow.py --verify build/first/result.npz

The second process recomputes objectives, bounds and diagnostics from
the saved decisions. To compare algorithms with the same initial points
and multiple seeds, continue to :doc:`../guide/benchmark`.
