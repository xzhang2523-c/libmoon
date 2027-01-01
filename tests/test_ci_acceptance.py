"""Test failure conditions of the acceptance checks without network access."""
from xml.etree import ElementTree as ET

import pytest

from scripts import ci_acceptance as gate
from scripts import verify_results


def junit(tmp_path, *, drop=None, skip=None, reason="CUDA unavailable", duplicate=None):
    root = ET.Element("testsuite")
    required = sorted(gate.REQUIRED | gate.MODERN | gate.CONTROL)
    cases = required + [f"test_panel.test_ok[{i}]" for i in range(2100)]
    if duplicate:
        cases.append(duplicate)
    for test in cases:
        if test == drop:
            continue
        module, name = test.split(".", maxsplit=1)
        row = ET.SubElement(root, "testcase", classname=f"tests.{module}", name=name)
        if test == skip:
            ET.SubElement(row, "skipped", message=reason)
    output = tmp_path / "junit.xml"
    ET.ElementTree(root).write(output)
    return output


def test_mandatory_cases_must_pass_once_even_with_plenty_of_other_tests(tmp_path, monkeypatch):
    monkeypatch.delenv("LIBMOON_UC_DATA", raising=False)
    case = sorted(gate.CONTROL)[0]
    report = gate.junit(junit(tmp_path, drop=case), "current")
    assert report["required"] == len(gate.REQUIRED | gate.MODERN)
    for change in (dict(drop=case), dict(skip=case), dict(duplicate=case)):
        with pytest.raises(ValueError, match="mandatory"):
            gate.junit(junit(tmp_path, **change), "full")


def test_new_skip_requires_review(tmp_path, monkeypatch):
    monkeypatch.delenv("LIBMOON_UC_DATA", raising=False)
    with pytest.raises(ValueError, match="Unexpected skip"):
        gate.junit(junit(tmp_path, skip="test_panel.test_ok[3]", reason="wrong version"), "full")
    data = gate.junit(junit(tmp_path, skip="test_panel.test_ok[3]"), "full")
    assert data["skips"] == {"CUDA": 1}


@pytest.mark.parametrize("base", [None, "0" * 40])
def test_change_set_without_explicit_base(monkeypatch, base):
    def git(command, **kwargs):
        if command[1] == "cat-file":
            return header + b"\n\nparent mentioned in commit message"
        assert command[1] == "diff" and "HEAD^" in command
        return "+++ b/libmoon/x.py\n@@ -0,0 +1 @@\n+x\n"

    monkeypatch.setattr(gate.subprocess, "check_output", git)
    header = b"tree " + b"1" * 40
    assert gate.change_set(base) == {}
    header += b"\nparent " + b"2" * 40
    assert gate.change_set(base) == {"libmoon/x.py": {1}}


def test_changed_lines_match_git_hunks_including_deletions():
    diff = """diff --git a/libmoon/x.py b/libmoon/x.py
--- a/libmoon/x.py
+++ b/libmoon/x.py
@@ -8 +8,2 @@
-x
+y
+z
@@ -10 +11,0 @@
-p
@@ -14 +14 @@
-a
+b
diff --git a/tests/a.py b/tests/a.py
+++ b/tests/a.py
@@ -1 +1 @@
"""
    assert gate.added_lines(diff) == {"libmoon/x.py": {8, 9, 14}}


def test_coverage_uses_unrounded_counts_and_denies_missing_modules():
    def sample(hits, total):
        return {"summary": dict(num_statements=total, num_branches=0,
                                covered_lines=hits, covered_branches=0),
                "executed_lines": list(range(1, hits + 1)),
                "missing_lines": list(range(hits + 1, total + 1))}

    core = "libmoon/solver/gradient/x.py"
    data = {"files": {core: sample(9, 10), "libmoon/metrics/y.py": sample(9, 10),
                      "libmoon/model/z.py": sample(6, 10)}}
    result = gate.coverage_report(data, {core: set(range(1, 13))})
    assert result["measurements"]["libmoon/"] == (24, 30)
    assert result["untested_changes"] == {core: [10]}
    with pytest.raises(ValueError, match="modified executable"):
        gate.coverage_report(data, {core: {10}})
    with pytest.raises(ValueError, match="Missing coverage"):
        gate.coverage_report(data, {"libmoon/unknown.py": {1}})
    data["files"][core] = sample(8999, 10000)
    with pytest.raises(ValueError, match="gradient/ below"):
        gate.coverage_report(data, {})


def test_saved_hypervolume_union_ignores_duplicates_and_exterior_points():
    points = [[1., 3.], [3., 1.], [3., 3.], [1., 3.], [4., 0.]]
    assert verify_results.area(points, [4., 4.]) == pytest.approx(5.)
    with pytest.raises(ValueError, match="non-finite"):
        verify_results.area([[1., float("nan")]], [4., 4.])


@pytest.mark.parametrize("profile", ["baseline", "current", "full"])
@pytest.mark.parametrize("name", ["SCUC-UCJL30", "PGLIB-UC-RTS"])
def test_only_known_external_uc_inputs_can_be_absent(profile, name, monkeypatch):
    monkeypatch.delenv("LIBMOON_UC_DATA", raising=False)
    case = ET.Element("testcase", classname="tests.test_uc_benchmarks",
                      name=f"test_pinned_real_data[{name}]")
    reason = "Set LIBMOON_UC_DATA to the directory of the two verified inputs"
    skipped = ET.SubElement(case, "skipped", message=reason)
    assert gate.skip_reason(case, profile) == "external UC inputs"
    with monkeypatch.context() as ctx:
        ctx.setenv("LIBMOON_UC_DATA", "configured")
        with pytest.raises(ValueError, match="Unexpected skip"):
            gate.skip_reason(case, profile)
    skipped.set("message", "corrupt data")
    with pytest.raises(ValueError, match="Unexpected skip"):
        gate.skip_reason(case, profile)
    skipped.set("message", reason)
    case.set("name", "test_cost_and_security_records")
    with pytest.raises(ValueError, match="Unexpected skip"):
        gate.skip_reason(case, profile)
