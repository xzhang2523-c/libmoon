Multi-objective reinforcement learning (MORL) in Python
========================================================

.. meta::
   :description: Inspect a two-component reward in MO-HalfCheetah with Gymnasium and MuJoCo. Compare six-seed MO-Ant and HalfCheetah results for LS, mTche and PMGDA.

In multi-objective reinforcement learning (MORL), a policy can trade
speed for energy efficiency. In LibMOON+, MO-HalfCheetah-v2 reports
two rewards per step. Sum each component over an episode to get a
return pair. The goal is to maximize both components.

.. rst-class:: moon-links

`MORL code on GitHub <https://github.com/xzhang2523-c/libmoon/blob/main/examples/morl_environments.py>`__
:doc:`Install LibMOON+ <../start/Installation>`
:doc:`Compare six-seed results <../catalog/results/morl/README>`

Inspect one episode
-------------------

From the repository root, install the ``morl`` extra for Gymnasium
and MuJoCo. First list the objectives in order. Then run one episode
with seeded random actions and a fresh output directory.

.. code-block:: bash

   python -m pip install "packages/libmoon-0.2.2-py3-none-any.whl[morl]"
   python -I examples/morl_environments.py --list --environment MO-HalfCheetah-v2
   python -I examples/morl_environments.py --environment MO-HalfCheetah-v2 \
       --seeds 207 --output build/morl-check

Open ``build/morl-check/result.json``. The first entry in ``episodes``
contains ``vector_return`` in the order given by ``contract.objectives``.
Both components include an alive bonus. This checks the environment
before training. The accompanying NPZ file holds the actions and rewards.

Compare policies
----------------

In the :doc:`MO-Ant and MO-HalfCheetah experiment <../catalog/results/morl/README>`,
each method targets six directions. Hypervolume measures coverage, while
angle error measures how closely each return follows the requested ray.
On HalfCheetah, PMGDA had the highest mean hypervolume and modified
Tchebycheff had the lowest mean angle error across six seeds.
Keep training, policy selection and final evaluation budgets separate.

* For reproducible trajectory replay, see the
  :doc:`Swimmer workflow <../catalog/docs/MORL_ENVIRONMENT_AND_WORKFLOW>`.
* Install ``morl-baselines`` for
  :doc:`PG-MORL, MORL/D and CAPQL <../catalog/docs/MORL_BASELINES>`.
* For ``GPILSTraining`` and ``GPILSPredictor``, install ``morl-gpils``
  and follow the :doc:`GPI-LS workflow <../catalog/docs/GPI_LS_WORKFLOW>`.
