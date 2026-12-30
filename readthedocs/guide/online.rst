Online multi-objective optimization
===================================

Use this workflow when you receive a differentiable vector of losses at
each round and want one solution for a fixed preference. Both methods in
`Liu et al. (TMLR 2026) <https://openreview.net/forum?id=MUTRffB3af>`_
update a live decision and a probability vector over the objectives.

* ``OMDTCH`` keeps a running mean of the decisions evaluated so far.
* ``AdaOMDTCH`` keeps nondominated decisions. A rejected decision shares
  its unit mass equally among its dominators. A new decision that displaces
  old ones inherits all their accumulated mass. Equal losses are ties.

Compare both methods
--------------------

Install the checkout containing these solvers. The earlier 0.2.2 release
predates this module. Run the following from the checkout root.

.. code-block:: console

   python -I examples/online_tch.py --dual eg
   python -I examples/online_tch.py --dual pgd

For a stream of observations, compute fresh losses on the current
parameters and call ``step`` once per round. This small example uses two
squared losses and the same observation scale at each round.

.. code-block:: python

   import torch
   from libmoon.solver.online import AdaOMDTCH, OMDTCH

   x = torch.tensor(0.0, requires_grad=True)
   solver = AdaOMDTCH(x, [0.8, 0.2], lr=0.1, dual_lr=0.2, dual="eg",
                      bounds=(-2.0, 2.0))
   for targets in ([1.0, -1.0], [0.9, -1.1], [1.1, -0.9]):
       solver.step((x - x.new_tensor(targets)).square())
   print(solver.solution(), solver.dual_weights, solver.archive_weights)

Inputs and outputs
------------------

Pass a trainable tensor or an iterable such as ``model.parameters()``.
Use finite float32 or float64 leaves on one device with the same dtype.
The preference has at least two nonnegative entries summing to one.
The Tchebycheff score is the largest preference-weighted loss after
subtracting an optional fixed ``reference`` vector (default zero).

``step(losses)`` expects one differentiable vector of shape ``(m,)``.
Use ``torch.stack`` to combine scalar losses. The solver computes its own
gradient and updates parameters in place. It leaves existing ``.grad``
buffers alone. Avoid a second optimizer step. Optional lower and upper
bounds must broadcast to each parameter and contain the initial point.

``lr`` controls primal descent. ``dual_lr`` controls ascent using
exponentiated gradients (``"eg"``) or Euclidean simplex projection
(``"pgd"``). Both updates use the weights and losses from the same round.
``dual_weights`` reports the weights for the next round.

After at least one step, ``solution()`` returns a detached tensor or a
tuple in input order. It averages pre-update parameters, excluding the
unobserved next decision. It leaves the live parameters unchanged. For
models, only the supplied parameters are averaged. Manage any buffers
such as batch normalization statistics separately.

The adaptive method compares raw loss vectors across rounds. Keep all
objectives comparable over time. Noisy minibatches can change the archive.
Its ``archive_weights`` sum to ``n_steps``. Each survivor requires a full
parameter snapshot, so consider uniform averaging for large models or long
streams of mutually nondominated decisions.
