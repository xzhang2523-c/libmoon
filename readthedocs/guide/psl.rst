Pareto set learning and SVH-PSL
===============================

A Pareto set learner maps a preference vector to a decision. For example,
a single model can predict twenty VLMOP2 designs for twenty preferences.
These predictions share training history, so they count as one trained
model when measuring variation across random seeds.

Train with differentiable objectives
------------------------------------

The following short run uses the SVH-PSL loss directly on differentiable
objectives. Resume from the saved checkpoint into a new directory.

.. code-block:: bash

   python -I examples/conditional_psl_workflow.py \
       --rule svh_psl --seed 0 --updates 20 --output build/psl-a
   python -I examples/conditional_psl_workflow.py \
       --rule svh_psl --seed 0 --updates 10 \
       --checkpoint build/psl-a/checkpoint.pt --output build/psl-b

The second process adds ten updates, bringing the total to thirty.
Inspect ``build/psl-b/prediction.npz`` for ``preferences``, ``x`` and
``y``. Use ``checkpoint.pt`` to continue training. The same script accepts
``ls``, ``tche``, ``epo`` and ``pmgda`` for new runs. Only restore
checkpoints you trust.

Learn with expensive evaluations
--------------------------------

Install the ``mobo`` extra. ``SVHPSLSolver`` fits Gaussian processes and
uses their lower confidence bounds to train a conditional model. The
example starts with 20 designs and acquires two more batches of five.

.. code-block:: bash

   python -I examples/svh_psl.py

The initial matrix is in the unit cube. The solver reports observed
designs and returns predictions in physical coordinates. After at least
one acquisition, ``solver.predict(preferences)`` generates new designs
without spending additional objective evaluations. A budget equal to
the initial design size leaves the model unfitted.

See the :doc:`SVH-PSL example <../catalog/examples/svh_psl>`
and :doc:`../gallery/pareto`. For a learner trained exclusively on
previous measurements, see :doc:`offline`.

Training options
----------------

:doc:`PaLoRA <../catalog/examples/palora>` mixes low-rank adapters for a
shared model. The :doc:`PSL examples <../catalog/examples/psl_methods>`
show a hypervolume loss with Voronoi preferences, a black-box Neural-ES
update and a single-pass MOSEL update.
