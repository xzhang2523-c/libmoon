What LibMOON+ provides
======================

A multi-objective optimizer can return a set of decisions, a model that
generates decisions, or a record of evaluations. Choose the output before
choosing the algorithm.

* **A fixed number of decisions.** For eight alternatives, optimize eight
  rows directly. Some solvers associate each row with a preference. Others
  distribute solutions over the front without assigning rays.
* **A reusable model.** Learn a map from preferences to designs or model
  parameters. A new preference can then be evaluated without retraining.
* **A query archive.** When function calls are expensive, spend a fixed
  budget and retain every observation. When the archive is frozen, train
  a surrogate and keep its predictions separate from measured values.
* **A trained policy or network.** In learning applications, specify which
  parameters the tasks share and how each loss or return is evaluated.

.. figure:: ../../docs/figures/overview/solvers.svg
   :width: 100%
   :alt: LibMOON+ solver families and the problem families illustrated in the repository.

   Solver families are grouped by the type of problem and the information
   available to the optimizer.

From LibMOON to LibMOON+
------------------------

The `NeurIPS 2024 paper <https://doi.org/10.52202/079017-0065>`__ describes
the original library. The current repository adds, among other workflows,
:doc:`SPREAD and MosT <../guide/finite>`, :doc:`SVH-PSL <../guide/psl>`,
:doc:`offline design <../guide/offline>` and
:doc:`many-objective problems <../guide/many>`.

Import the package as ``libmoon``. Record the Git revision with each
experiment because development builds can share a version number.
