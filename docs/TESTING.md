# Checking a local installation

Use Python 3.11 or 3.12. Run the build in a packaging environment, starting
with an empty `dist/` directory. Run the tests in separate environments.

```bash
python -m pip install build
python -m build
python -I scripts/verify_bundle.py --create-manifest
python -I scripts/verify_bundle.py
python -I scripts/verify_results.py
```

## Versions and artifacts

Set the version once in [libmoon/_version.py](../libmoon/_version.py). The package
metadata, `libmoon.__version__`, manual and archive checks all use that value.
Advance the PEP 440 version for changes to `libmoon/` or the packaging inputs,
for example `0.3.0.dev1` → `0.3.0.dev2` → `0.3.0rc1` → `0.3.0`.
Run `python -I scripts/check_version.py --base <full-base-sha>` for the CI check.
A release tag uses `v` followed by the exact version. Private image workflows
map `vX.Y.Z-dev.N` to the wheel version `X.Y.Z.devN`.

CI builds a wheel from the sdist once and shares those exact bytes across jobs.
Keep archives outside Git. Use the candidate for the tested commit and check
`SHA256SUMS` before installation. Do not rebuild or overwrite an existing release.
A release requires separate review and approval. Older 0.2.2 development snapshots
must still be identified by their commit and checksum.

## Minimal environment

After installing the base wheel, run these checks before installing test or
optional dependencies. The README checker requires a base-only environment.
The wheel checker reinstalls the specified local wheel without dependencies.

```bash
python -I scripts/check_wheel.py dist/*.whl
python -I scripts/check_minimal_readme.py --output-dir build/validation/minimal
```

## Installed distribution

Use a separate environment with CPU PyTorch installed. The distribution
harness runs tests and examples outside the checkout and verifies the installed
import location. Supply an unused output directory for each invocation.

```bash
wheel=(dist/*.whl)
python -m pip install "${wheel[0]}[dev,mobo-modern,value-only-ea]"
python -I scripts/validate_distribution.py --with-mobo --output-dir build/validation/wheel
python -I -m pytest --import-mode=importlib -q tests/test_re37_epo_infeasibility.py
```

Add `--data-root /path/to/mtl_data` to the distribution command to enable
the three real tabular examples using [local CSVs](../libmoon/third_party/DATASETS.md).
For the control stack on Linux, see the [prerequisites](SUPPORTED_USER_WORKFLOWS.md).
Install the `morl-gpils` extra before running the following command.

```bash
python -I scripts/validate_distribution.py --morl-only --output-dir build/validation/control
```

The control gate requires all eight tests. The general suite skips cases for
missing datasets, devices, platforms or optional dependencies. Inspect its
JUnit output for details. To run source tests, use `python -m pytest -q`
from the checkout with test dependencies installed.

## Rebuild

Use `python -m pip install build` followed by `python -m build`. The source
archive includes examples, tests and the result records. Only the repository
contains the prebuilt archives and their checksum file. Matching the version
string alone does not establish file identity.

## Continuous integration

Pushes, pull requests and manual runs use the [acceptance workflow](../.github/workflows/check.yml).
The packaging job checks syntax and numerical result records, builds the source archive, then
builds one wheel from it. All platforms download and verify those same bytes before installing.
A clean environment runs the actual README example before adding any development dependencies.

| Platform | Python | PyTorch | Required scope |
|---|---|---|---|
| Linux | 3.11 | 2.6.0 CPU | Full suite, branch coverage, modern acquisitions, value-only, control and recovery |
| Windows | 3.12 | 2.6.0 CPU | Current CPU dependencies and modern acquisitions |
| Linux | 3.11 and 3.12 | 2.2.1 CPU | Baseline dependencies and image loaders |
| Windows | 3.11 | 2.2.1 CPU | Baseline dependencies and image loaders |

Each profile runs both source and installed-wheel suites. The wheel is installed before source
tests so isolated children can use `python -I`. [Acceptance checks](../scripts/ci_acceptance.py)
require named CPU cases, reject unexpected skips and check collection size. A skipped GPU
case is never counted as passed. External CSV tests require a separately supplied dataset.
The two pinned UC cases may skip only when `LIBMOON_UC_DATA` is absent.
Set `uc_data` on a manual acceptance run to download and verify both input
hashes in the full job. With that directory configured, both cases must pass
in the source suite and again with the installed wheel.
The full profile also requires all eight installed control lifecycles and records the
independent method and many-objective workflows.

### Coverage and evidence

The full Linux profile measures statements and branches together. It requires 80% for
the package and 90% each for the gradient solver tree and metrics. The changed-line check
requires 90% of executable library lines added or replaced against the event base commit.
For a manual run or a new branch, the parent of HEAD is the comparison point. A change
with no executable lines reports a zero denominator. The previous coverage configuration
for archived demos and backup programs is preserved. It is listed in [pyproject.toml](../pyproject.toml).
The full gate is measured in one process environment without merging results across systems.
Compatibility jobs have separate test reports.

To reproduce the coverage checks, install the full profile and the wheel in a dedicated
environment, use a Git checkout with the comparison commit available, and run from its root.

```bash
python -m coverage run -m pytest -q --junitxml=build/source.xml
python -m coverage json -o build/coverage.json
python -I scripts/ci_acceptance.py --junit build/source.xml --profile full --coverage build/coverage.json --base "$(git rev-parse HEAD^)" --output build/acceptance.json
```

### Private candidate

Each job retains test evidence, including failure logs. The final job requires packaging,
minimal installation and the entire matrix to succeed. On the private develop branch, it saves a private
artifact with the wheel, source distribution, `SHA256SUMS` and `COMMIT` for 30 days.
The workflow uses read-only repository permissions. It has no publishing step.
