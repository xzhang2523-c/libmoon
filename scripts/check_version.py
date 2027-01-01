"""Enforce version progression on the package surface without importing Torch."""
import argparse
import ast
from pathlib import Path
import re
import subprocess

from packaging.version import Version


ROOT = Path(__file__).resolve().parents[1]
VERSION_FILE = "libmoon/_version.py"


def parse_version(source):
    assignments = [node for node in ast.parse(source).body if isinstance(node, ast.Assign)]
    if len(assignments) == 1:
        node = assignments[0]
        if (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "__version__"):
            text = ast.literal_eval(node.value)
            if isinstance(text, str) and re.fullmatch(r"\d+\.\d+\.\d+(?:\.dev\d+|rc\d+)?", text):
                version = Version(text)
                if str(version) == text:
                    return version
    raise ValueError("Expected one canonical X.Y.Z, X.Y.Z.devN or X.Y.ZrcN version")


def check_progress(previous, current, changed):
    if current < previous or (changed and current == previous):
        raise ValueError(f"Bump {VERSION_FILE} beyond {previous} for package changes")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def check_tag(tag, version):
    canonical = f"v{version}"
    # The private container workflows take vX.Y.Z-dev.N from GitHub Releases.
    if tag not in {canonical, canonical.replace(".dev", "-dev.")}:
        raise ValueError(f"Tag must match {canonical}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    version = parse_version((ROOT / VERSION_FILE).read_text(encoding="utf-8"))
    if args.tag:
        check_tag(args.tag, version)
    if git("ls-files", "packages/*.whl", "packages/*.tar.gz", "packages/SHA256SUMS"):
        raise ValueError("Build candidate archives in dist/ outside version control")
    base = args.base
    if not base or base == "0" * 40:
        parents = git("rev-list", "--parents", "-1", "HEAD").split()
        base = parents[1] if len(parents) > 1 else ""
    if base:
        if not re.fullmatch("[0-9a-f]{40}", base):
            raise ValueError("Expected a full base commit hash")
        if git("ls-tree", "--name-only", base, "--", VERSION_FILE):
            previous = parse_version(git("show", f"{base}:{VERSION_FILE}"))
        else:
            # Transition from the last setup.py-only release.
            previous = Version("0.2.2")
        changed = git("diff", "--name-only", base, "--", "libmoon", "setup.py",
                      "pyproject.toml", "MANIFEST.in")
        check_progress(previous, version, bool(changed))
    print(f"PASS libmoon {version}")


if __name__ == "__main__":
    main()
