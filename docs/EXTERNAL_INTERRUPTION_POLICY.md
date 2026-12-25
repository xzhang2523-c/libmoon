# External interruptions and retries

User instruction, 2026-09-26: desktop restarts/updates and comparable special
external interruptions may be retried or completed. The requirement is to avoid
selecting attempts by favorable results, not to discard a planned experiment
merely because the application hosting it restarted.

For this project:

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

For synthetic-evaluation-v1, the user identified the interruption after 205
completed jobs as a ChatGPT desktop update/restart. DTLZ2/MGDA/seed 105 had only
started.json. That original directory was preserved under
benchmarks/formal-synthetic-evaluation/interruptions, and the authorized retry is
recorded in external-interruptions.json. Original protocol/source archives are
unchanged; this document and the ledger record the retry-policy amendment.
