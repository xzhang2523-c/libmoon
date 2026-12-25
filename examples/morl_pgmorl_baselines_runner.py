"""Compatibility entry for the installed morl_pgmorl_baselines_runner workflow."""
from libmoon.solver.morl.pgmorl_baselines_workflow import (write_json, now, to_torch_stats, ObservationTrackedArchive, wrappers, restore_wrappers, policy_state, Runner, main)


if __name__ == "__main__":
    main()
