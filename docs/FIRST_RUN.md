# Your first LibMOON result

This tutorial solves a small two-objective problem, saves five solutions,
checks them in a separate process and plots them. It is a short introduction,
not a performance benchmark. Thirty updates are not a convergence guarantee.

Run commands from the root of this source checkout. The example scripts come
with the repository; installing the wheel alone does not install an `examples`
command. These instructions target the current working checkout, which may
contain changes not available in a published PyPI release.

## 1. Install in your own environment

Use Python 3.11 and the following PowerShell commands to create a dedicated
CPU environment.

```powershell
py -3.11 -m venv .venv-user
.\.venv-user\Scripts\python.exe -m pip install --upgrade pip
.\.venv-user\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv-user\Scripts\python.exe -m pip install . -c constraints/cpu-tested.txt
.\.venv-user\Scripts\python.exe -m pip check
.\.venv-user\Scripts\python.exe -I -c "import libmoon, torch; print(libmoon.__file__); print(torch.__version__)"
```

For Linux (bash), use these equivalent commands:

```bash
python3.11 -m venv .venv-user
.venv-user/bin/python -m pip install --upgrade pip
.venv-user/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.venv-user/bin/python -m pip install . -c constraints/cpu-tested.txt
.venv-user/bin/python -m pip check
.venv-user/bin/python -I -c "import libmoon, torch; print(libmoon.__file__); print(torch.__version__)"
.venv-user/bin/python -I examples/synthetic_workflow.py --method tche --device cpu --epochs 30 --output build/first-run/result.npz
.venv-user/bin/python -I examples/synthetic_workflow.py --verify build/first-run/result.npz
```

The printed LibMOON path should be inside `.venv-user`'s `site-packages`.
The `-I` option keeps the repository's import path out of this check. For the
remaining steps, Linux users replace the PowerShell interpreter path with
`.venv-user/bin/python`.

For a GPU installation, use the separate [CUDA installation instructions](SUPPORTED_USER_WORKFLOWS.md).
Keep the environment's PyTorch build and intended execution device explicit.

## 2. Solve and save

```powershell
.\.venv-user\Scripts\python.exe -I examples/synthetic_workflow.py --method tche --device cpu --epochs 30 --output build/first-run/result.npz
```

The example uses ZDT1 with five decision variables and two objectives. It starts
five solutions, applies Tchebycheff scalarization and performs 30 Adam updates.
Both objectives are minimized. Its five preference vectors are scalarization
weights; they are not promises that solutions will lie on assigned target rays.

The last output line should say `Saved and verified 5 solutions on cpu` followed
by your output path. The JSON report includes the hypervolume reference point,
the number of updates, the stopping reason and preference semantics. A
`max_epochs` stopping reason means the update budget was exhausted.

The NPZ contains `x` (five decision vectors), `y` (their two objective values),
initial decisions, preferences, metadata and diagnostics. Use a new output
path to preserve previous results: this example overwrites an existing file.

## 3. Reload and independently check the saved result

```powershell
.\.venv-user\Scripts\python.exe -I examples/synthetic_workflow.py --verify build/first-run/result.npz
```

This command runs on CPU without optimizing again. It recomputes the objectives
from the saved decisions, checks bounds and checks the saved diagnostics. Its
last line should start with `Verified saved objectives, feasibility and diagnostics`.
This validates the saved final state; the separate research benchmark performs
the more expensive full training-trajectory replay.

## 4. Plot the two objectives

Save the following as `plot_first_run.py` in the repository root:

```python
import numpy as np
import matplotlib.pyplot as plt

with np.load("build/first-run/result.npz", allow_pickle=False) as result:
    y = result["y"]

fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(y[:, 0], y[:, 1], label="Five solutions after 30 updates")
ax.set(xlabel="Objective 1 (minimize)", ylabel="Objective 2 (minimize)",
       title="LibMOON first run: ZDT1")
ax.legend()
fig.tight_layout()
fig.savefig("build/first-run/front.png", dpi=160)
```

Run it with `.\.venv-user\Scripts\python.exe -I plot_first_run.py` and open
`build/first-run/front.png`. Each point is one returned solution. The plot shows
the trade-offs found in this short run; it does not establish Pareto optimality
or coverage of the true front. Hypervolume values from different reference
points or different problem definitions are not directly comparable.

## If a command fails

| Symptom | Check |
| --- | --- |
| `ModuleNotFoundError: libmoon` | Use the same `.venv-user` interpreter for installation and execution. |
| `can't open file ... examples/...` | Run from the source checkout root; the wheel alone does not contain these repository scripts. |
| CUDA requested but unavailable | Start with `--device cpu`, or follow the CUDA setup page. A CPU-only Torch build does not imply that your machine lacks a GPU. |
| Verification fails after editing the archive | Preserve the original file and error. Run a new example to a new output path; do not change the check to make the edited file pass. |
| The points do not lie on the true Pareto front | Thirty updates are a workflow demonstration. Use the fixed protocols and multi-seed results for algorithm comparisons. |

## Continue from here

- [Define your own problem and gradient rule](EXTENDING_LIBMOON.md).
- [Save a tabular model and run portable inference](TABULAR_MODEL_BUNDLE.md).
- [Choose a method using its tested support and limitations](SUPPORTED_USER_WORKFLOWS.md).
- [Inspect benchmark results and their configuration](EVALUATION_RESULTS.md).

The README solve/save/reload path is exercised by the base-only installation
check in CI. Broader workflow and device tests are described in [testing](TESTING.md).
