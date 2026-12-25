# Software verification

The package keeps the Python import `libmoon` and version `0.2.2`. Identify a
build by its Git revision and the matching SHA-256 manifest. Use
`python -I scripts/verify_bundle.py` to check the bundled archives against
this checkout, then follow [the installation checks](TESTING.md).

## Automated acceptance

The [workflow](../.github/workflows/check.yml) rebuilds the archive and wheel
for each revision, verifies their contents and tests the installed package
separately from the checkout. The private candidate on main includes its
commit identifier and checksums. See the job reports for the test counts,
named required cases, reasons for skips and coverage for that revision.
The [test matrix and thresholds](TESTING.md#continuous-integration) document
which platforms and optional backends each job covers.

Changes since the first private snapshot include structured EPO failure
diagnostics, numerical validation, differential evolution with batched
parents and fixed coordinates, and regression checks for interrupted updates.
The [three saved RE37 inputs](RE37_EPO.md) still require the original strict
formulation to report infeasibility. The historical evaluation records are
unchanged.

## Initial private snapshot on Linux CPU

The rows below describe commit `85cb634828c7088dd5490c2f2cccff842320cbeb`.
Its 221 library files matched the wheel built from
`7c89004b7d63fca7d59f022aef07d410d7addafc`. Subsequent private revisions
have changed library code. Check the workflow for the specific revision
when comparing results.

| Python 3.11 environment | Test scope | Passed | Skipped | Failures or errors |
|---|---|---:|---:|---:|
| PyTorch 2.6.0, BoTorch 0.11.3 | Installed distribution | 2,282 | 377 | 0 |
| PyTorch 2.2.1, BoTorch 0.10.0 | Installed distribution | 2,209 | 393 | 0 |
| PyTorch 2.6.0, MORL-Baselines 1.3.0 | Required control lifecycle tests | 8 | 0 | 0 |
| Both PyTorch environments | [RE37 EPO regression](RE37_EPO.md) added after the general test runs | 3 each | 0 | 0 |

These rows are separate checks and overlap. The environments used local
dependency installations and a fresh installation of the packaged wheel.
The base-only environment also passed dependency checks, the README example,
saving and cross-process verification. Both general environments exercised
the Adult, Credit and COMPAS examples and verified the exported predictors
using external data. CUDA and platform-specific skips are excluded from the
pass counts. The installed method check also passed for the enabled value-only, MORL and GPI-LS workflows. No formal training was performed.

[Commands](TESTING.md) · [Supported workflows](SUPPORTED_USER_WORKFLOWS.md) ·
[Historical evaluation records](EVALUATION_RESULTS.md)
