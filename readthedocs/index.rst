LibMOON+ for multi-objective optimization in PyTorch
====================================================

Use LibMOON+ to find several trade-offs in one run, train a model that
responds to a new preference, or choose which designs to evaluate next.
The Python package is ``libmoon``.

.. rst-class:: moon-links

:doc:`Install LibMOON+ <start/Installation>`
:doc:`Run the CPU example <start/Quick_start>`
:doc:`Choose a solver <guide/Framework>`

**Where to start.** With differentiable objectives, try
:doc:`three weighted solutions on ZDT1 <start/Quick_start>`.
With a fixed table of past evaluations, use :doc:`guide/offline`.
If you can afford a few new measurements, use :doc:`guide/mobo`.

.. container:: moon-nav

   .. toctree::
      :maxdepth: 1
      :caption: Getting started

      start/Installation
      start/Introduction
      start/Quick_start

   .. toctree::
      :maxdepth: 1
      :caption: User guide

      guide/Task
      guide/Framework
      guide/many

   .. toctree::
      :maxdepth: 1
      :caption: Optimization methods

      guide/finite
      guide/psl
      guide/offline
      guide/mobo
      guide/black_box
      guide/learning

   .. toctree::
      :maxdepth: 1
      :caption: Benchmarks and results

      guide/benchmark
      results/overview
      results/mobo

   .. toctree::
      :maxdepth: 1
      :caption: Developer guide

      develop/new_dataset
      develop/add_method
      develop/custom_architecture

   .. toctree::
      :maxdepth: 1
      :caption: API reference

      apis/Libmoon_problem
      apis/Libmoon_solver
      apis/Libmoon_metric

   .. toctree::
      :maxdepth: 1
      :caption: Gallery

      gallery/aggfuns
      gallery/pareto

`GitHub repository <https://github.com/xzhang2523-c/libmoon>`__ ·
`Examples <https://github.com/xzhang2523-c/libmoon/tree/main/examples>`__ ·
`Original LibMOON paper <https://doi.org/10.52202/079017-0065>`__

This manual follows the development code. Several builds share package
version ``0.2.2``. Keep the wheel, examples and results from the same checkout.
