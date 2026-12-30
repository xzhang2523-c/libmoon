# LibMOON+ documentation

[Read the manual](https://libmoondocs.readthedocs.io/en/latest/) · [Examples](../examples/) · [Results](../results/)

Use the [bundled wheel](../packages/) from the same checkout as the examples. Several development builds share version `0.2.2`.

## Getting started

- [Installation](start/Installation.rst)
- [What LibMOON+ provides](start/Introduction.rst)
- [Quick start on CPU](start/Quick_start.rst)
- [Chinese quick start](start/zh.rst)

## User guide

- [Pareto sets, fronts and preferences](guide/Task.rst)
- [Choose a solver](guide/Framework.rst)
- [Many-objective problems](guide/many.rst)

## Optimization methods

- [Finite sets with gradients](guide/finite.rst)
- [Pareto set learning and SVH-PSL](guide/psl.rst)
- [Online MOO with OMD-TCH and AdaOMD-TCH](guide/online.rst)
- [Offline optimization with fixed data](guide/offline.rst)
- [Multi-objective Bayesian optimization (MOBO)](guide/mobo.rst)
- [Value-only and zeroth-order search](guide/black_box.rst)
- [Multi-task learning with MGDA and FAMO](guide/learning.rst)
- [Multi-objective reinforcement learning (MORL)](guide/morl.rst)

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

## Repository collections

The manual builds the [algorithm directory](https://libmoondocs.readthedocs.io/en/latest/catalog/methods/index.html) from the method table and paper identifiers in the root README. Each entry in [methods.py](methods.py) connects the implementation to the mathematical notes, a runnable example or a regression test, and available scores. When adding a paper identifier, add the corresponding method entry. A missing entry stops the build.

The same build imports [workflow notes](../docs/), [derivations](../academic/), [reports](../results/) and [example scripts](../examples/). [records.py](records.py) renders the grouped measurements and counts. [manual.py](manual.py) extracts signatures from the Python syntax tree without importing optional backends. The generated `catalog/` is disposable and ignored by Git. Edit the underlying files. The published version of the two historical factory notes describes the active `n_obj` argument. Bundled source archives remain unchanged.

## Build locally

From the repository root in a Python 3.11 environment, run

```bash
python -m pip install -r readthedocs/requirements.txt
python -m sphinx -W --keep-going -b html readthedocs build/manual
python readthedocs/check_site.py build/manual
```

Open `build/manual/index.html`. Sphinx reads figures and recorded data from this checkout. Building the manual requires no training data, solver backends or GPU.

The HTML build writes `sitemap.xml` using the same canonical URLs as the rendered pages. Read the Docs supplies `READTHEDOCS_CANONICAL_URL`. Local builds use the public `/en/latest/` address by default. Keep previously published anchors when changing guide headings.

Edit [index.rst](index.rst) to change the homepage and sidebar together. Preserve the case of existing page names when editing published URLs. To reproduce the contour figure, run `python -I readthedocs/gallery/plot_contours.py` with the matching library installed.
