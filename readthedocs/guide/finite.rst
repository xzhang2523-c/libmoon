Finite sets with gradients
==========================

.. meta::
   :description: Use gradient-based multi-objective optimization in PyTorch to find Pareto trade-offs. Try weighted sums, EPO and PMGDA with a small CPU example.

When each design can be evaluated and differentiated, decide whether you
need a prescribed trade-off for each row or a well-distributed set.

Weights and rays
----------------

The :doc:`CPU example <../start/Quick_start>` uses ``GradAggSolver``.
Change ``agg_name`` to ``"LS"`` to minimize a weighted sum, or use
``"mTche"`` to divide by positive weights. Check the resulting distribution
on a nonconvex front in :doc:`../gallery/pareto`.

For a target direction use ``EPOSolver`` or ``PMGDASolver``. EPO needs
strictly positive rays and strictly positive objectives throughout the
run. PMGDA accepts nonnegative, nonzero rays. To check a small example
with the repository's positive rays, run

.. code-block:: bash

   python -I examples/synthetic_workflow.py --method pmgda --device cpu --epochs 30 --output build/rays.npz
   python -I examples/synthetic_workflow.py --verify build/rays.npz

If a linear program fails, preserve the method, seed and solver status.
The :doc:`RE37 diagnostic <../catalog/docs/RE37_EPO>`
shows how to inspect an infeasible subproblem.

Optimizing a population
-----------------------

**MosT** uses a transport plan to assign objectives across designs.
**SPREAD** fits a conditional denoiser and guides a population through
reverse steps. Neither requires a prescribed ray for each candidate.

.. code-block:: bash

   python -I examples/most.py
   python -I examples/spread.py

MosT starts eight VLMOP1 designs in two dimensions. SPREAD starts
sixteen VLMOP2 designs in three dimensions. The examples illustrate
different interfaces, so their scores cannot rank the two methods.

For SPREAD, extract the nondominated part of the returned archive with
``result["y"][result["nondominated_indices"]]``. Record
``result["point_evaluations"]`` because training and line search also
consume evaluations. If only a fixed table is available, use
:doc:`OfflineSPREAD <offline>`.

Choosing a finite set
---------------------

* Follow preference rays and absolute constraints with :doc:`FERERO <../catalog/examples/ferero>`.
* For a scalar preference loss, :doc:`FOOPS <../catalog/examples/foops>` uses first derivatives
  and an auxiliary decision to estimate a penalty for leaving the weak Pareto set.
  The example compares each requested ray with the final normalized losses.
  Solve again for each new preference. Related solvers include
  :doc:`PMM and ParetoM³ <../catalog/examples/preference>`.
* Redistribute two-objective weights with :doc:`SURF <../catalog/examples/surf>`
  or use the :doc:`PHN-HVVS loss <../catalog/examples/psl_methods>` directly on designs.
  :doc:`POM <../catalog/examples/pom>` selects a candidate batch from posterior samples.
  :doc:`ParetoFlow <../catalog/examples/offline_generators>` needs an offline table.
* Use :doc:`STCH-Set <../catalog/examples/stch_set>` for a small number of
  designs covering hundreds of objectives.
