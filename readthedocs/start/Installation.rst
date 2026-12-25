Installation
============

Use a checkout of `LibMOON+ <https://github.com/xzhang2523-c/libmoon>`__.
The examples live in the repository. The bundled wheel is built for Python
3.11 or later and declares PyTorch ``>=2.2.1,<2.7``. The commands below use
Python 3.11 and CPU PyTorch on Linux.

.. code-block:: bash

   git clone https://github.com/xzhang2523-c/libmoon.git
   cd libmoon
   git rev-parse HEAD
   python3.11 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   python -I scripts/verify_bundle.py
   python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
   python -m pip install packages/libmoon-0.2.2-py3-none-any.whl
   python -m pip check
   python -I -c "import libmoon, torch; print(libmoon.__file__, torch.__version__)"

On Windows, create the environment with ``py -3.11 -m venv .venv`` and
activate it in PowerShell with ``.\.venv\Scripts\Activate.ps1``.
On macOS, use ``python -m pip install torch==2.6.0`` with the default package
index. For CUDA, choose a compatible PyTorch build and check
``torch.cuda.is_available()`` before requesting ``--device cuda``.

The final command should print a path under the new environment's
``site-packages``. Isolated mode (``-I``) keeps a local source tree from
masking the installed wheel. To work from source, use ``python -m pip install .``
in a fresh environment with PyTorch already installed.

Optional dependencies
---------------------

The :doc:`Quick_start` needs only the base package. Select extras for the
workflow you plan to use. For example, to use the modern Bayesian methods
with the same wheel, run

.. code-block:: bash

   python -m pip install "packages/libmoon-0.2.2-py3-none-any.whl[mobo-modern]"
   python -m pip check

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Extra
     - Use it for
   * - ``mobo``
     - The Gaussian-process version of SVH-PSL and inherited Bayesian methods.
   * - ``mobo-modern``
     - qLogEHVI, qLogNParEGO and transfer with SMOG.
   * - ``value-only-ea``
     - Evolutionary search with the supported pymoo backend.
   * - ``images``
     - Image loaders for MultiMNIST and CIFAR workflows.
   * - ``morl``
     - Gymnasium and MuJoCo control environments.
   * - ``morl-baselines``
     - PG-MORL, MORL/D and CAPQL with their external dependencies.
   * - ``morl-gpils``
     - Continuous-action GPI-LS, including pycddlib.
   * - ``dev``
     - Tests, coverage, linting and package builds.

Use Linux or WSL for the full control stack. Building pycddlib on Ubuntu
requires a compiler toolchain and GMP headers. Supply datasets separately.
See the `dependency definitions <https://github.com/xzhang2523-c/libmoon/blob/main/setup.py>`__
and `device guide <https://github.com/xzhang2523-c/libmoon/blob/main/docs/DEVICE_POLICY.md>`__.
