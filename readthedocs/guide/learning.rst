.. _multi-task-learning-and-control:

Multi-task learning in PyTorch with MGDA and FAMO
==================================================

.. meta::
   :description: Train a shared PyTorch network with three regression heads, compare MGDA and FAMO on CPU and verify inference without updates. Explore MultiMNIST results.

In multi-task learning (MTL), one update to a shared layer can help
one task and hurt another. LibMOON+ lets you change how the losses
are combined while keeping the network and training data fixed.

.. rst-class:: moon-links

`Training code on GitHub <https://github.com/xzhang2523-c/libmoon/blob/main/examples/custom_neural_workflow.py>`__
:doc:`Install LibMOON+ <../start/Installation>`
:doc:`See multi-task benchmarks <../catalog/results/mtl/README>`

Shared neural networks
----------------------

This CPU example uses the base package. It computes one loss for each
of three regression heads. Run the script from the repository root
with MGDA and FAMO, then reload the MGDA model for inference.
The ``mgda`` option uses ``MGDAUBCore`` on shared-parameter gradients.

.. code-block:: bash

   python -I examples/custom_neural_workflow.py --method mgda --epochs 2 --output build/mtl
   python -I examples/custom_neural_workflow.py --method famo --epochs 2 --output build/mtl-famo
   python -I examples/custom_neural_workflow.py --consume build/mtl/model.pt --output build/predict

Compare the three entries in ``task_MSE`` in each run's ``result.json``. A lower
average can hide a regression on a single task. The last command uses
the inference bundle on demonstration inputs. In ``build/predict/result.json``,
``model_updates_this_process`` should be zero.
See :doc:`../develop/new_dataset` and :doc:`../develop/custom_architecture`
to replace the data or network.

For image tasks, the :doc:`MultiMNIST guide <../catalog/docs/MULTIMNIST_WORKFLOW>`
and :doc:`grouped CIFAR-100 guide <../catalog/docs/CIFAR100_GROUPED_MOO>`
describe different task definitions. For tabular prediction, save the
training preprocessing with the
:doc:`model bundle <../catalog/docs/TABULAR_MODEL_BUNDLE>`.

Continuous control
------------------

If the model acts in an environment and receives vector rewards,
follow the :doc:`multi-objective reinforcement learning guide <morl>`.
