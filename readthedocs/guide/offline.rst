Offline optimization with fixed data
====================================

Use offline optimization when a table of previous measurements is the
only information available during selection. Supply paired, finite rows
of physical designs ``X`` and minimization objectives ``Y``. Bounds have
shape ``(2, n_var)``, with lower bounds first.

Choose how to select candidates
-------------------------------

**DOMOO** learns a conditional map. Call ``predict`` for specific
nonnegative preferences whose rows sum to one. Call ``select`` to combine
candidates from the map and a surrogate search. The returned ``source``
labels identify which pool supplied each design.

**OfflineSPREAD** fits a differentiable proxy and generates a finite
archive. Here the proxy replaces every call to the real objective during
selection. The result records both surrogate and true evaluation counts.

.. code-block:: python

   import numpy as np
   from libmoon.solver.offline import OfflineSPREAD

   # Reproducible stand-in for a table of prior measurements.
   x = np.linspace(-1, 1, 64)[:, None]
   y = np.column_stack(((x[:, 0] - 0.5)**2, (x[:, 0] + 0.5)**2))
   model = OfflineSPREAD([[-1.0], [1.0]], seed=0, hv_ref=[2.5, 2.5])
   chosen = model.fit(x, y).select(8)
   assert chosen["true_evaluations"] == 0
   print(chosen["x"].shape, chosen["y_pred"].shape)

Keep predictions and measurements separate
------------------------------------------

``y_pred`` contains model estimates. Freeze the candidate list before
obtaining any new measurements. If evaluation is possible, report the
observed outcomes separately and quantify prediction error.

.. code-block:: bash

   python -I examples/domoo.py
   python -I examples/offline_spread.py

Both examples create synthetic historical data and evaluate the selected
designs afterwards. The final check is separate from training. See the
:doc:`DOMOO guide <../catalog/docs/DOMOO>`
for the screening procedure and surrogate assumptions.

Continuous generation
---------------------

The :doc:`offline generators example <../catalog/examples/offline_generators>`
fits PCD and ParetoFlow on the same fixed table. PCD conditions a denoiser
on target losses. ParetoFlow guides a flow with an objective predictor.
Both return designs for later evaluation.
