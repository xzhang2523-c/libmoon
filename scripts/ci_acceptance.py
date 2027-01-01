"""Validate CPU acceptance reports. Run from the repository root with Python 3.11+."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree

# These are individual acceptance examples. A test-count threshold alone can
# silently succeed when an entire integration module is skipped on collection.
REQUIRED = {
    "test_jacobian_backends.test_coupling_preserves_diagonal",
    "test_jacobian_backends.test_mgda_solver_fixed_start_and_legacy_name",
    "test_minimize_api.test_registered_method",
    "test_backward_api.test_training_matches_materialized_reference[2-MGDA]",
    "test_backward_api.test_training_matches_materialized_reference[2-MGDAUB]",
    "test_gradient_defaults.test_explicit_tolerance_is_unchanged[None-4]",
    "test_gradient_defaults.test_default_uses_requested_budget[cpu-fp64-MGDAUBSolver]",
    "test_version_policy.test_runtime_matches_installation",
    "test_mgda_optimality.test_numpy_analytic_extreme_scale",
    "test_hv_gradient_oracle.test_duplicate_assignment_and_zero_boundary_convention",
    "test_pmgda_directional_step.test_adam_can_reverse_valid_correction_but_directional_step_does_not",
    "test_numerical_boundaries.test_unknown_backend_status_remains_distinct_from_infeasible",
    "test_gradient_state_boundaries.test_famo_restores_after_pending_step_without_changing_bounds",
    "test_psl_failure_recovery_contract.test_invalid_objective_preserves_replayable_input_and_boundary[cpu-hv1]",
    "test_hv2_engineering_workflow.test_generic_model_update_full_state_recovery_and_inference[3]",
    "test_custom_neural_workflow.test_custom_model_full_epoch_recovery_and_input_binding[mgda]",
    "test_multimnist_training_resume.test_epoch_resume_exactly_matches_continuous_training[famo]",
    "test_cifar100_grouped_moo.test_complete_epoch_checkpoint_matches_next_real_update[epo]",
    "test_cifar100_conditional_hv2.test_author_clipping_matches_independent_actual_update",
    "test_qlogehvi_real_backend_contract.test_real_fit_and_candidate_equal_independent_botorch_program",
    "test_mobo_precise_gp.test_false_native_success_is_checked_and_repaired",
    "test_bounded_mobo.test_attempts_failures_duplicates_and_budget",
    "test_tabular_workflow.test_bundle_predict_cli_in_fresh_directory_without_training_csv",
    "test_value_only_ea.test_failed_oracle_attempts_spend_budget_and_block_unsafe_recovery",
    *{f"test_re37_epo_infeasibility.test_restricted_dominance_infeasible[{name}]"
      for name in ("MOO_RE37_EPO_seed0", "PSL_RE37_EPO_seed0", "PSL_RE37_EPO_seed2")},
}
MODERN = {
    "test_qlognparego_fitted_reference.test_fitted_qlognparego_matches_direct_botorch[cpu-0]",
    "test_value_only_ea.test_mid_batch_fresh_recovery_preserves_future_queries_and_budget[2-nsga2]",
}
CONTROL = {
    "test_gpils_workflow.test_real_gpils_nonper_boundary_and_counted_evaluation",
    "test_gpils_workflow.test_per_matches_native_outer_iteration_and_fresh_process_recovery",
    "test_morl_runner_training_contract.test_pgmorl_warmup_evolution_and_iteration_boundary_recovery",
    "test_morl_runner_training_contract.test_morld_full_loop_and_interrupted_native_exchange_recovery",
    "test_morl_runner_state_contract.test_capql_cli_real_transitions_evaluation_and_resume",
}


EXTERNAL_UC = {
    "test_uc_benchmarks.test_pinned_real_data[SCUC-UCJL30]",
    "test_uc_benchmarks.test_pinned_real_data[PGLIB-UC-RTS]",
}


def skip_reason(case, profile):
    skip = case.find("skipped")
    reason = skip.get("message", "") + " " + (skip.text or "")
    test = case.get("classname", "") + "." + case.get("name", "")
    if "CUDA" in reason and ("unavailable" in reason or "not available" in reason
                             or "requires CUDA" in reason):
        return "CUDA"
    if "Windows process handles and power API" in reason and "tabular_watchdog" in test:
        return "Windows APIs"
    if "require an external CSV data root" in reason and "test_extended" in test:
        return "external CSV"
    if (test.removeprefix("tests.") in EXTERNAL_UC and not os.getenv("LIBMOON_UC_DATA")
            and skip.get("message", "") == "Set LIBMOON_UC_DATA to the directory of the two verified inputs"):
        return "external UC inputs"
    if profile == "baseline" and "botorch.acquisition.multi_objective.parego" in reason:
        return "baseline BoTorch"
    if profile != "full" and ("optional morl extra" in reason or any(
            f"could not import '{dep}'" in reason
            for dep in ("cdd", "gymnasium", "mujoco", "morl_baselines", "mo_gymnasium"))):
        return "optional control dependencies"
    raise ValueError(f"Unexpected skip {test} {reason[:300]}")


def junit(path, profile):
    passed, skips = Counter(), Counter()
    for case in ElementTree.parse(path).iter("testcase"):
        module = case.get("classname", "").removeprefix("tests.")
        name = f"{module}.{case.get('name')}"
        if case.find("error") is not None or case.find("failure") is not None:
            raise ValueError(f"Failed test {name}")
        if case.find("skipped") is not None:
            skips[skip_reason(case, profile)] += 1
        else:
            passed[name] += 1
    required = set(REQUIRED)
    if os.getenv("LIBMOON_UC_DATA"):
        required.update(EXTERNAL_UC)
    if profile != "baseline":
        required.update(MODERN)
    if profile == "full":
        required.update(CONTROL)
    missing = sorted(k for k in required if passed[k] != 1)
    if missing or passed.total() < 2100:
        raise ValueError(f"Missing or duplicate mandatory cases {missing}, passed {passed.total()}")
    return dict(passed=passed.total(), required=len(required), skips=dict(skips))


def added_lines(diff):
    """Read new-side hunk positions in a zero-context git diff."""
    paths = {}
    current = None
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            current = None
        elif line.startswith("+++ b/"):
            name = line[6:]
            if name.startswith("libmoon/") and name.endswith(".py"):
                current = paths.setdefault(name, set())
        elif line.startswith("@@ ") and current is not None:
            match = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", line)
            if not match:
                raise ValueError("Unrecognized git hunk")
            start, count = int(match[1]), int(match[2] or 1)
            current.update(range(start, start + count))
    return paths


def change_set(base):
    if not base or base == "0" * 40:
        # Only a true root has no incremental changes to measure. A shallow
        # checkout can hide a parent from HEAD^, so inspect the commit itself.
        header = subprocess.check_output(
            ["git", "cat-file", "commit", "HEAD"]).partition(b"\n\n")[0]
        if not any(line.startswith(b"parent ") for line in header.splitlines()):
            return {}
        base = "HEAD^"
    if base != "HEAD^" and not re.fullmatch(r"[a-f0-9]{40}", base):
        raise ValueError("Expected a full base commit hash")
    diff = subprocess.check_output(
        ["git", "diff", "--no-ext-diff", "--no-color", "--no-renames", "-U0", base,
         "--", "libmoon"], encoding="utf-8", errors="replace")
    return added_lines(diff)


def coverage_report(data, changes):
    files = {Path(k).as_posix(): v for k, v in data["files"].items()}
    # Coverage.py retains the project's source exclusions for archived programs.
    # A new unmeasured library module must never silently clear the diff gate.
    omitted = {"/backup/", "/auto_tester/", "/manual_tester/", "/gan_tester/",
               "/moogan/", "/tester/", "/visulization/"}
    outside = sorted(set(changes) - set(files))
    unknown = [k for k in outside if not any(s in k for s in omitted)]
    if unknown:
        raise ValueError(f"Missing coverage records for {unknown}")
    rows = {}
    for prefix in ("libmoon/", "libmoon/solver/gradient/", "libmoon/metrics/"):
        parts = [v["summary"] for k, v in files.items() if k.startswith(prefix)]
        covered = sum(v["covered_lines"] + v["covered_branches"] for v in parts)
        total = sum(v["num_statements"] + v["num_branches"] for v in parts)
        if not total:
            raise ValueError(f"Empty coverage group {prefix}")
        rows[prefix] = (covered, total)
    hit = count = 0
    misses = {}
    for path, lines in changes.items():
        if path not in files:
            continue
        covered = lines.intersection(files[path]["executed_lines"])
        missing = lines.intersection(files[path]["missing_lines"])
        hit += len(covered)
        count += len(covered) + len(missing)
        if missing:
            misses[path] = sorted(missing)
    rows["modified executable lines"] = (hit, count)
    summary = dict(measurements=rows, untested_changes=misses, archived_files=outside)
    for name, (hits, total) in rows.items():
        minimum = 80 if name == "libmoon/" else 90
        if hits * 100 < minimum * total:
            raise ValueError(f"{name} below {minimum}% ({hits}/{total}). {summary}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--junit", type=Path, required=True)
    parser.add_argument("--profile", choices=["baseline", "current", "full"], required=True)
    parser.add_argument("--coverage", type=Path)
    parser.add_argument("--base", help="Commit preceding the change set")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = junit(args.junit, args.profile)
    if args.coverage:
        raw = json.loads(args.coverage.read_text(encoding="utf-8"))
        report.update(coverage_report(raw, change_set(args.base)))
    text = json.dumps(report, indent=2)
    print(text)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
