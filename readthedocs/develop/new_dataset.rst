Use your own dataset
====================

The smallest data adapter in the repository is the CPU regression example
in `custom_neural_workflow.py <https://github.com/xzhang2523-c/libmoon/blob/main/examples/custom_neural_workflow.py>`__.
It expects four finite arrays in an NPZ file. Rows are samples.

.. list-table::
   :header-rows: 1

   * - Split
     - Input matrix
     - Target matrix
   * - Training
     - ``train_x``, shape ``(N, 7)``
     - ``train_y``, shape ``(N, 3)``
   * - Development
     - ``dev_x``, shape ``(M, 7)``
     - ``dev_y``, shape ``(M, 3)``

Test the file format
--------------------

Generate a small regression dataset with a known feature order. Replacing
these arrays with your measurements leaves the training loop unchanged.

.. code-block:: python

   from pathlib import Path
   import numpy as np

   rng = np.random.default_rng(7)
   x = rng.normal(size=(120, 7)).astype("float32")
   y = np.column_stack((x[:, 0], x[:, 1] - x[:, 0], x[:, 2] ** 2))
   Path("build").mkdir(exist_ok=True)
   np.savez("build/tasks.npz", train_x=x[:96], train_y=y[:96],
            dev_x=x[96:], dev_y=y[96:])
   np.savez("build/inputs.npz", x=x[96:])

.. code-block:: bash

   python -I examples/custom_neural_workflow.py --method mgda \
       --data build/tasks.npz --epochs 2 --output build/train
   python -I examples/custom_neural_workflow.py --consume build/train/model.pt \
       --inputs build/inputs.npz --output build/inference

The inference file uses the key ``x`` and optionally ``y``.
The output ``predictions.npz`` contains ``prediction`` with shape
``(24, 3)``. Passing only inputs allows inference without labels.

For measured data, split by the unit of generalization before fitting
preprocessing. Keep the training transformation and feature order for
inference. If the input or task count changes, update the validation
checks and :doc:`custom_architecture` together.
