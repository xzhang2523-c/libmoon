# External interruptions and retries

After an external interruption, resume or retry the original run under the
same protocol. Keep the full attempt history so results cannot be selected
based on performance.

- Verify whether the original process still exists before starting another.
- Preserve the interrupted directory, identity and all available evidence.
- Record the external cause and its evidence; unknown causes need investigation.
- Reuse the same frozen code, seed, data, hyperparameters and budget.
- Retry the interrupted job and continue jobs that were never started. Do not
  rerun completed jobs simply because their measured performance is poor.
- Keep a global attempt ledger. A legacy worker's local attempt counter may
  reset in a new directory; this does not erase the global retry history.
- Report missing interrupted compute as unknown, not zero. Completed-attempt
  cost summaries do not account for unrecorded work lost in the interruption.

In the synthetic evaluation, an external interruption affected DTLZ2/MGDA
at seed 105 after 205 completed jobs. The original attempt had only a start
record. Its retry used the same configuration and was recorded separately.
