# LibMOON+ documentation

[Read the manual](https://libmoondocs.readthedocs.io/en/latest/) · [Examples](../examples/) · [Results](../results/)

Use the [bundled wheel](../packages/) from the same checkout as the examples. Several development builds share version `0.2.2`.

## Getting started

- [Installation](start/Installation.rst)
- [What LibMOON+ provides](start/Introduction.rst)
- [Quick start on CPU](start/Quick_start.rst)

## User guide

- [Pareto sets, fronts and preferences](guide/Task.rst)
- [Choose a solver](guide/Framework.rst)
- [Many-objective problems](guide/many.rst)

## Optimization methods

- [Finite sets with gradients](guide/finite.rst)
- [Pareto set learning and SVH-PSL](guide/psl.rst)
- [Offline optimization with fixed data](guide/offline.rst)
- [Bayesian optimization and SMOG](guide/mobo.rst)
- [Value-only and zeroth-order search](guide/black_box.rst)
- [Multi-task learning and control](guide/learning.rst)

## Benchmarks and results

- [Run and verify a benchmark](guide/benchmark.rst)
- [Read the benchmark results](results/overview.rst)
- [MOBO benchmark results](results/mobo.rst)

## Developer guide

- [Use your own dataset](develop/new_dataset.rst)
- [Add a problem or a gradient rule](develop/add_method.rst)
- [Change the network architecture](develop/custom_architecture.rst)

## API reference

- [libmoon.problem and get_problem](apis/Libmoon_problem.rst)
- [libmoon.solver](apis/Libmoon_solver.rst)
- [libmoon.metrics](apis/Libmoon_metric.rst)

## Gallery

- [Contours of aggregation functions](gallery/aggfuns.rst)
- [VLMOP2 solutions and learned fronts](gallery/pareto.rst)

## Build locally

From the repository root in a Python 3.11 environment, run

```bash
python -m pip install -r readthedocs/requirements.txt
python -m sphinx -W --keep-going -b html readthedocs build/manual
```

Open `build/manual/index.html`. Sphinx reads figures and recorded data from this checkout. Building the manual requires no training data, solver backends or GPU.

Edit [index.rst](index.rst) to change the homepage and sidebar together. Preserve the case of existing page names when editing published URLs. To reproduce the contour figure, run `python -I readthedocs/gallery/plot_contours.py` with the matching library installed.
