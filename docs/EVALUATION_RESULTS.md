# Evaluation records

[Tables and method-level statistics](../results/mtl/README.md) ·
[Per-seed records](../results/mtl/seeds.json) ·
[Source report hashes](../results/mtl/source_hashes.json)

These records summarize historical runs, each bound to its original problem,
method and evaluation protocol. The 113 summary rows include multiple views
of some runs. The additional CIFAR-100 models and value-only query records
have different units. Do not sum all panels into an experiment count.

| Panel | Coverage | Metric and budget |
|---|---|---|
| Finite MOO | 14 configurations × RE21/RE37 × 3 seeds, 83/84 | HV over the returned finite set. RE37 EPO seed 0 is infeasible |
| Engineering PSL | 6 methods × RE21/RE37 × 3 seeds, 34/36 | RE37 EPO seeds 0 and 2 are infeasible. The surviving score is one observation |
| HVPSL author configurations | 12/12 | HV1/HV2 at the 1,000-update boundary. Other boundaries of the same trajectories are excluded |
| MultiMNIST | 8 methods × 3 seeds, 24/24 | Training-side validation. HV over 21 preferences with reference (3, 3). No official-test evaluation |
| Engineering MOBO | 6 methods, 96/96 | 160 charged vectors including 32 initial vectors. RE21 and RE34 use seeds 0–2. RE35 and RE37 use 40–44. RE35 uses scrambled Sobol initialization, the others use LHS |
| Adult | 18/18 | [Validation and held-out views](ADULT_MOBO.md) of the same fixed searches. HV reference (1.01, 1.01) |
| MORL | 63 + 12 = 75 | PG-MORL, MORL/D and CAPQL cover seven environments. [GPI-LS](GPI_LS_WORKFLOW.md) covers four |
| Grouped CIFAR-100 | [63 models](CIFAR100_GROUPED_RESULTS.md) | Five methods, three seeds, known task ID. Each seed has one or five points |
| Value-only search | [27 histories](../results/mtl/value_only.json) | NSGA-II, MOEA/D and Sobol on RE21, RE35 and RE37. Each uses 300 vector queries, including duplicates |

## Reading the numbers

- HV denotes hypervolume. Compare values only under matched reference points,
  objectives, budgets and output conventions. Statistics use successful seeds
  and the sample standard deviation. The [three failed EPO states](RE37_EPO.md)
  have a null HV and status `NATIVE_INFEASIBLE`. A single observation has no SD.
- MultiMNIST validation HV was rechecked for all 24 models. For the first six
  methods, the 18 numerical and complete-state checks passed. Exact correct
  counts across runtimes agreed for 16 of those 18 models. COSMOS and PBI
  supply the other six models. These checks have different scopes.
- The engineering MOBO tables use the final accepted results after repairs.
  Counts are logical queries. Reused points and independent verification
  calls affect physical cost differently.
- Control tasks maximize reward. Historical native archives and deterministic
  preference evaluations have different output and action semantics. The
  records retain their profiles. The table is unsuitable for a pooled ranking.
  For Walker2d GPI-LS the three original training, selection and final evaluation
  totals are 600,000, 7,837,381 and 155,799 interactions respectively. Replay
  and interrupted work are separate. Unknown overhead remains unknown.

## Offline verification

Run `python -I scripts/verify_results.py` from the repository root. It groups
the saved seed metrics, checks failures and paired searches, verifies query
and interaction totals, and integrates the CIFAR-100 rectangles from model
losses. It also checks the rendered [tables](../results/mtl/README.md). To refresh
the Markdown after a validated data change, use `--write`.

The included JSON contains metrics and counts only. Source hashes identify the
archived reports used for extraction. The script checks the supplied values
without accessing those archives, training models or reading individual data.
