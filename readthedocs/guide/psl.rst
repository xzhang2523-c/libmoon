.. _pareto-set-learning-and-svh-psl:

Pareto set learning in PyTorch with SVH-PSL
=============================================

.. meta::
   :description: Train one PyTorch model on VLMOP2, resume SVH-PSL from a checkpoint and inspect designs for 20 preferences. Compare HyperNet and LORPMAN on MultiMNIST.

Pareto set learning (PSL) trains one model to map preferences to designs.
In the example below, changing the preference produces a new VLMOP2
design without another training run. All 20 predictions share one
training history, so they count as one model when comparing seeds.

.. rst-class:: moon-links

`SVH-PSL code on GitHub <https://github.com/xzhang2523-c/libmoon/blob/main/examples/conditional_psl_workflow.py>`__
:doc:`Install LibMOON+ <../start/Installation>`
:doc:`Compare PSL models <../catalog/results/PSL/README>`

Train with differentiable objectives
------------------------------------

Run these commands from the repository root with the base package.
The first run trains with the SVH-PSL loss on differentiable objectives.
The second resumes in a fresh directory.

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

To plot the predicted front, use the two columns of ``y`` as the axes.
Each row of ``x`` holds the ten decision variables behind the corresponding
point. Keep the preference rows aligned if you sort the points for display.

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
