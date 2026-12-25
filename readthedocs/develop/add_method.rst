Add a problem or a gradient rule
================================

Use a gradient callback to test a new rule on a deterministic problem
with independent rows. The example below implements a weighted sum with
an analytical optimum, giving a direct check on gradient direction.

Define two losses
-----------------

For a decision ``(u, v)`` the two objectives have minima at ``(1, 0)``
and ``(−1, 0)``. Provide matching NumPy and differentiable PyTorch paths.
Run both Python blocks in the same session.

.. code-block:: python

   import numpy as np
   import torch
   from libmoon.problem.synthetic.mop import BaseMOP
   from libmoon.solver.gradient.methods import GradientCallbackSolver

   class TwoWells(BaseMOP):
       def __init__(self):
           super().__init__(2, 2, np.full(2, -2.0), np.full(2, 2.0))
           self.problem_name = "TwoWells"

       def _evaluate_torch(self, x):
           u, v = x[:, 0], x[:, 1]
           return torch.stack((1 + (u - 1)**2 + v**2,
                               1 + (u + 1)**2 + v**2), dim=1)

       def _evaluate_numpy(self, x):
           u, v = x[:, 0], x[:, 1]
           return np.column_stack((1 + (u - 1)**2 + v**2,
                                   1 + (u + 1)**2 + v**2))

Combine objective gradients
---------------------------

The callback receives detached copies as keyword arguments. The Jacobian
has shape ``(K, m, n)``. Reduce the objective axis to return a finite
``(K, n)`` gradient with the input dtype and device. Adam handles the
descent sign and box projection.

.. code-block:: python

   def weighted(*, jacobian, decisions, losses, preferences, iteration):
       return torch.einsum("km,kmn->kn", preferences, jacobian)

   problem = TwoWells()
   prefs = torch.tensor([[0.75, 0.25], [0.25, 0.75]], dtype=torch.float64)
   solver = GradientCallbackSolver(
       problem, prefs, weighted, preference_meaning="scalarization_weights",
       hv_ref=[15.0, 15.0], n_epoch=100, step_size=0.05, tol=None,
   )
   result = solver.solve(torch.zeros((2, 2), dtype=prefs.dtype))
   np.testing.assert_allclose(problem.evaluate(result["x"]), result["y"])
   print(result["x"])

For weights summing to one, the optimum is ``(w1 − w2, 0)``. Expect
the first row near ``(0.5, 0)`` and the second near ``(−0.5, 0)``.
The supplied example also checks the weighted objective gap.

.. code-block:: bash

   python -I examples/custom_problem_and_method.py --device cpu --output build/custom.npz
   python -I examples/custom_problem_and_method.py --verify build/custom.npz

See the `callback implementation <https://github.com/xzhang2523-c/libmoon/blob/main/libmoon/solver/gradient/methods/callback_solver.py>`__
for validation and the handling of bounds.
