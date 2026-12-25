Change the network architecture
===============================

Start with the `three-task training loop <https://github.com/xzhang2523-c/libmoon/blob/main/examples/custom_neural_workflow.py>`__.
Copy it into your project so the model, data contract and saved state can
evolve together. The short example uses a shared encoder and three scalar
heads. To widen the encoder, change both ends of each connection.

.. code-block:: python

   import torch
   from torch import nn

   class UserNetwork(nn.Module):
       def __init__(self):
           super().__init__()
           self.shared = nn.Sequential(nn.Linear(7, 32), nn.Tanh())
           self.heads = nn.ModuleList(nn.Linear(32, 1) for _ in range(3))

       def forward(self, x):
           features = self.shared(x)
           return torch.cat([head(features) for head in self.heads], dim=1)

   model = UserNetwork()
   assert model(torch.zeros(4, 7)).shape == (4, 3)

Keep the training state consistent
----------------------------------

1. Retain ``shared`` for the parameters used to compute the task Jacobian.
   Preserve one loss per output column. The example's FAMO path uses a
   positive loss offset and updates its state after the optimizer step.
2. Change the architecture identifier in the training configuration and
   the inference check together. If the task count changes, also adapt
   data validation, the loss function, FAMO's task count and stored shapes.
3. Save a new checkpoint. Compare predictions before and after loading.
   For a resume test, match the data, method and runtime, then compare a
   resumed epoch with an uninterrupted run.

For the original architecture, two one-epoch stages can be run as follows.

.. code-block:: bash

   python -I examples/custom_neural_workflow.py --method famo \
       --epochs 1 --output build/famo-a
   python -I examples/custom_neural_workflow.py --method famo \
       --epochs 1 --checkpoint build/famo-a/checkpoint.pt --output build/famo-b

Use ``model.pt`` for prediction and ``checkpoint.pt`` for continued
training. The checkpoint also carries optimizer, sampler and method
state. Only load trusted artifacts.
