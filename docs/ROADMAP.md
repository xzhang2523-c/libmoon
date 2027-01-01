# Compatibility, roadmap and external evidence

## Compatibility

The [source version](../libmoon/_version.py) follows PEP 440. A development
snapshot can change behavior. Record the full commit and wheel SHA-256.
The CPU acceptance matrix covers Python 3.11 and 3.12 with PyTorch 2.2.1
and 2.6.0 in the combinations defined in [CI](../.github/workflows/check.yml).
Package ranges are in [setup.py](../setup.py). A range alone is not a test
of every intermediate release, GPU or optional extension.

The [gradient entry points](GRADIENT_API.md) and historical module paths
are compatibility surfaces. For a rename, introduce the new spelling,
retain the old name through a documented migration window and test both.
List removals, default changes and new optional dependencies in the
[changelog](../CHANGELOG.md). Experimental registrations are process-local.
Version persisted schemas separately. Never infer that optimizer state from
a different implementation can be resumed exactly.

## Priorities

1. Extend independent gradient probes to more problem families. Keep coupled
   rows on the exact backend unless a row contract is established.
2. Collect comparable CPU and CUDA timing and allocation traces on fixed
   hardware, with error and failure budgets recorded.
3. Validate method-specific preference semantics and external entries
   before expanding the diagnostic benchmark. Separate stationarity,
   preference, finite-front and Pareto-set-learning evaluations.
4. Invite method authors to check a named commit and maintain public
   evidence for corrections, adoption and independent replications.

## External use and replication register

This register starts without assessed submissions. Missing entries do not
imply no use. A citation alone cannot establish a rerun. Use the
[report template](../.github/ISSUE_TEMPLATE/reproduction.md). After checking
a public, shareable record, add a row with the paper or team, role, commit,
problem, budget, reference, result, discrepancy and evidence URL. Distinguish
an external library user, an author review and an independent replication.
Record negative results too.

| Paper or team | Role | Version and protocol | Outcome | Evidence |
| --- | --- | --- | --- | --- |
| No reviewed entries yet | — | — | — | — |

Report unique independent teams and projects, external method contributions,
publicly verifiable benchmark uses and successful independent replications
over all assessed attempts. Show the reporting period and sample sizes.
