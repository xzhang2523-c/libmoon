Multi-task learning and control
===============================

Shared neural networks
----------------------

For multi-task learning, compute one loss per task before combining
gradients on the shared parameters. Keep the task-specific heads and
their updates explicit. A small CPU example trains a shared network
with three regression heads.

.. code-block:: bash

   python -I examples/custom_neural_workflow.py --method mgda --epochs 2 --output build/mtl
   python -I examples/custom_neural_workflow.py --consume build/mtl/model.pt --output build/predict

The second command uses the inference bundle on the demonstration inputs.
Check ``model_updates_this_process`` in ``result.json``. It should be zero.
See :doc:`../develop/new_dataset` and :doc:`../develop/custom_architecture`
to replace the data or network.

For image tasks, the :doc:`MultiMNIST guide <../catalog/docs/MULTIMNIST_WORKFLOW>`
and :doc:`grouped CIFAR-100 guide <../catalog/docs/CIFAR100_GROUPED_MOO>`
describe different task definitions. For tabular prediction, save the
training preprocessing with the
:doc:`model bundle <../catalog/docs/TABULAR_MODEL_BUNDLE>`.

Continuous control
------------------

In multi-objective reinforcement learning, the reported quantities are
vector returns to **maximize**. Keep training interactions, interactions
used for policy selection and final evaluation episodes separate.

* Start with the :doc:`environment guide <../catalog/docs/MORL_ENVIRONMENT_AND_WORKFLOW>`
  for observation and reward conventions.
* Use ``morl-baselines`` for
  :doc:`PG-MORL, MORL/D and CAPQL <../catalog/docs/MORL_BASELINES>`.
* For ``GPILSTraining`` and ``GPILSPredictor``, install ``morl-gpils``
  and follow the :doc:`GPI-LS workflow <../catalog/docs/GPI_LS_WORKFLOW>`.

The :doc:`recorded control comparison <../results/overview>` evaluates
three scalarization or gradient rules on two environments. Its numbers
apply to those runs only.
