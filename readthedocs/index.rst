.. _libmoon-for-multi-objective-optimization-in-pytorch:

Multi-objective optimization in Python with PyTorch
===================================================

.. meta::
   :description: Find Pareto trade-offs on CPU with LibMOON+. Run a PyTorch example on ZDT1, then choose a solver for designs, expensive experiments or shared models.

LibMOON+ is a Python library for multi-objective optimization (MOO).
Start with three preferences on ZDT1. Each row of the output gives
the two losses for one design. The example runs on CPU without a dataset.

.. rst-class:: moon-links

`LibMOON+ on GitHub <https://github.com/xzhang2523-c/libmoon>`__
:doc:`Install <start/Installation>`
:doc:`Run ZDT1 <start/Quick_start>`
:doc:`Compare solvers <guide/Framework>`

**Which problem are you solving?**

* To trace a Pareto front with gradients, :doc:`optimize a finite set <guide/finite>`
  and :doc:`compare the VLMOP2 plots <gallery/pareto>`.
* To serve new preferences without retraining, try :doc:`Pareto set learning <guide/psl>`.
* For one vector of losses per round, try :doc:`online multi-objective optimization <guide/online>`.
* For expensive experiments, use :doc:`multi-objective Bayesian optimization <guide/mobo>`.
  With only a fixed table of past measurements, use :doc:`guide/offline`.
* For policies with vector rewards, try :doc:`multi-objective reinforcement learning <guide/morl>`.
* To balance losses in one shared network, start with :doc:`multi-task learning <guide/learning>`.

.. container:: moon-nav

   .. toctree::
      :maxdepth: 1
      :caption: Getting started

      start/Installation
      start/Introduction
      start/Quick_start
      start/zh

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
      guide/online
      guide/offline
      guide/mobo
      guide/black_box
      guide/learning
      guide/morl
      catalog/methods/index

   .. toctree::
      :maxdepth: 1
      :caption: Benchmarks and results

      guide/benchmark
      results/overview
      results/mobo
      catalog/results/index
      catalog/project/metrics

   .. toctree::
      :maxdepth: 1
      :caption: Developer guide

      develop/new_dataset
      develop/add_method
      develop/custom_architecture
      catalog/examples/index
      catalog/docs/index

   .. toctree::
      :maxdepth: 1
      :caption: API reference

      apis/Libmoon_problem
      apis/Libmoon_solver
      apis/Libmoon_metric
      catalog/api/index

   .. toctree::
      :maxdepth: 1
      :caption: Gallery

      gallery/aggfuns
      gallery/pareto

   .. toctree::
      :maxdepth: 1
      :caption: Theory and project

      catalog/academic/index
      catalog/project/overview
      catalog/project/citation

`GitHub repository <https://github.com/xzhang2523-c/libmoon>`__ ·
:doc:`Example scripts <catalog/examples/index>` ·
`Original LibMOON paper <https://doi.org/10.52202/079017-0065>`__

This manual follows the development code. Several builds share package
version ``0.2.2``. Keep the wheel, examples and results from the same checkout.
