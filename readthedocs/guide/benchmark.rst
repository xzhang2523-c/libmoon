Run and verify a benchmark
==========================

Use the installed package for a paired synthetic experiment. This
diagnostic compares final objective sets under one protocol. To inspect
existing measurements without launching new runs, start with
:doc:`../results/overview`.

Run the default protocol
------------------------

Choose a new output directory. The default device is CUDA, so select CPU
explicitly for a portable first run.

.. code-block:: bash

   python -I -m libmoon.benchmark --device cpu --output build/diagnostic
   python -I -m libmoon.benchmark --verify build/diagnostic

The `default protocol <https://github.com/xzhang2523-c/libmoon/blob/main/libmoon/config/synthetic_diagnostic.json>`__
plans 36 runs. It pairs six methods (``ls``, ``tche``, ``mgda``, ``epo``,
``pmgda`` and ``svgd``) across ZDT1 and VLMOP2 with seeds 0, 1 and 2.
Each run starts eight designs and budgets 200 updates. Both problems
use the reference point (1.1, 1.1).

Read the output
---------------

1. Check ``manifest.json`` and ``protocol.json`` for the software, seed
   list, reference points and budget.
2. Check ``planned``, ``completed`` and ``failed`` in ``summary.csv``.
   The runner withholds final means for incomplete groups. Preserve
   individual failure records when comparing methods.
3. Compare hypervolume (higher is better) and inverted generational
   distance plus, IGD+ (lower is better), within one problem. IGD+
   depends on the sampled reference front.
4. Inspect ``record.json`` and ``arrays.npz`` for a completed method and
   seed. Verification checks the saved evidence, including checksums
   and independently recomputed quantities.

To include ``most`` or ``spread``, copy the JSON protocol, edit its
``methods`` list, and pass ``--config`` with the new file. Track actual
objective evaluations when methods do different amounts of work per
update. The `runner source <https://github.com/xzhang2523-c/libmoon/blob/main/libmoon/benchmark.py>`__
defines accepted fields and per-method settings.
