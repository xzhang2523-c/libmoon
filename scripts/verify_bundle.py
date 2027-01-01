"""Check a matched wheel and sdist against this checkout without extracting them."""

import argparse
from email.parser import BytesParser
import hashlib
from runpy import run_path
import re
from pathlib import Path, PurePosixPath
import tarfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]


# Only the fixed public RTS-GMLC window belongs in both archives.
SCUC_TABLES = {
    f"libmoon/problem/scuc/data/{stem}.csv"
    for stem in (
        "branch", "bus", "gen", "storage", "DAY_AHEAD_Natural_Inflow",
        "DAY_AHEAD_hydro", "DAY_AHEAD_pv", "DAY_AHEAD_regional_Load",
        "DAY_AHEAD_regional_Spin_Up_R1", "DAY_AHEAD_regional_Spin_Up_R2",
        "DAY_AHEAD_regional_Spin_Up_R3", "DAY_AHEAD_rtpv", "DAY_AHEAD_wind",
    )
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_metadata(data, version):
    message = BytesParser().parsebytes(data, headersonly=True)
    check(message.get_all("Name") == ["libmoon"], "Expected libmoon package metadata")
    check(message.get_all("Version") == [version], "Archive version differs from source")


def safe(name, stem):
    path = PurePosixPath(name)
    check(not path.is_absolute() and ".." not in path.parts and "\\" not in name, name)
    if path.suffix.lower() == ".csv":
        check(name.removeprefix(stem + "/") in SCUC_TABLES, name)
    check(path.suffix.lower() not in {".pth", ".pt", ".ckpt", ".pyc", ".pkl"}, name)
    check(not set(path.parts) & {".git", "build", "dist", "packages", "__pycache__"}, name)


def checkout(name):
    data = (ROOT / name).read_bytes()
    return data if name.endswith((".npz", ".png")) else data.replace(b"\r\n", b"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "dist")
    parser.add_argument("--create-manifest", action="store_true",
                        help="Create SHA256SUMS after checking a new build in an empty output directory")
    args = parser.parse_args()
    output = args.directory.resolve()
    version = run_path(str(ROOT / "libmoon" / "_version.py"))["__version__"]
    stem = f"libmoon-{version}"
    wheel_path = output / f"{stem}-py3-none-any.whl"
    source_path = output / f"{stem}.tar.gz"
    manifest = output / "SHA256SUMS"
    allowed = {wheel_path, source_path} | (set() if args.create_manifest else {manifest})
    check(set(output.iterdir()) == allowed and all(p.is_file() and not p.is_symlink() for p in allowed),
          "Expected exactly the wheel, source and optional checksum file")
    expected = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
                for p in (wheel_path, source_path)]
    if not args.create_manifest:
        check(sorted(manifest.read_text("ascii").splitlines()) == sorted(expected),
              "Package checksums differ")
    files = {p.relative_to(ROOT).as_posix() for p in (ROOT / "libmoon").rglob("*")
             if p.is_file() and p.suffix in {".py", ".md", ".txt", ".json", ".xml"}}
    files.update(SCUC_TABLES)
    with zipfile.ZipFile(wheel_path) as wheel:
        names = wheel.namelist()
        check(len(names) == len(set(names)), "Duplicate wheel entry")
        for name in names:
            safe(name, stem)
            check(name.startswith(("libmoon/", f"{stem}.dist-info/")), name)
        check_metadata(wheel.read(f"{stem}.dist-info/METADATA"), version)
        check(files == {x for x in names if x.startswith("libmoon/")}, "Wheel file set differs")
        for name in files:
            check(wheel.read(name) == checkout(name), f"Wheel mismatch for {name}")
        licenses = [n for n in names if n.endswith("/LICENSE")]
        check(len(licenses) == 1 and wheel.read(licenses[0]) == checkout("LICENSE"), "License")
    # Check the files actually delivered to readers. Never echo matched private data.
    for path in [ROOT / "README.md", *(ROOT / "docs").rglob("*.md")]:
        markdown = path.read_text(encoding="utf-8")
        check(r"\operatorname{" not in markdown, f"GitHub-incompatible math in {path.name}")
        check(not re.search(r"(?i)(?:ssh|scp)\s+-p\s+\d+|root@[\d.]|"
                            r"\b[A-Z]:[\\/]+Users[\\/]+|(?<![\w./])/(?:home|Users|root)/[^/\s]+/",
                            markdown), f"Check contact or machine-specific details in {path.name}")
    required = files | {"CITATION.cff", "CHANGELOG.md", "CONTRIBUTING.md",
                        ".github/PULL_REQUEST_TEMPLATE.md", "README.md", "LICENSE", "setup.py", "MANIFEST.in", "pyproject.toml",
                        "pytest.ini", "requirements-ci.txt", "docs/figures/scuc-front.png",
                        "docs/figures/scuc-nsga3.png",
                        "docs/figures/fmol-multimnist.png", "docs/figures/fmol-multi-radar.png",
                        "docs/figures/many-objective-radar.png", "docs/figures/fmol-mixed-radar.png",
                        "docs/figures/fmol-cifar-radar.png"}
    for folder in ("academic", "docs", "results", "scripts", "examples", "tests", "constraints", "research"):
        for p in (ROOT / folder).rglob("*"):
            # MANIFEST.in ships result reports and JSON, leaving raw run arrays in the checkout.
            if folder == "results" and p.suffix == ".npz":
                continue
            if p.is_file() and p.suffix in {".py", ".md", ".txt", ".json", ".npz"}:
                required.add(p.relative_to(ROOT).as_posix())
    required.update(p.relative_to(ROOT).as_posix()
                    for p in (ROOT / ".github/workflows").glob("*.yml"))
    required.update(p.relative_to(ROOT).as_posix()
                    for p in (ROOT / ".github/ISSUE_TEMPLATE").glob("*.md"))
    seen = set()
    with tarfile.open(source_path, "r:gz") as tar:
        for m in tar:
            safe(m.name, stem)
            if m.isdir():
                continue
            check(m.isfile() and m.name.startswith(stem + "/"), m.name)
            name = m.name.split("/", 1)[1]
            check(name not in seen, name)
            seen.add(name)
            if name == "PKG-INFO":
                check_metadata(tar.extractfile(m).read(), version)
            elif name in required:
                check(tar.extractfile(m).read() == checkout(name), f"Source mismatch for {name}")
            else:
                check(name == "setup.cfg" or name.startswith("libmoon.egg-info/"), f"Unexpected source member {name}")
    check("PKG-INFO" in seen, "Missing sdist metadata")
    check(required <= seen, f"Missing source files {sorted(required - seen)}")
    if args.create_manifest:
        with manifest.open("x", encoding="ascii", newline="\n") as fp:
            fp.write("\n".join(expected) + "\n")
    print(f"PASS both SHA-256 sums, {len(files)} library files, {len(required)} source files")


if __name__ == "__main__":
    main()
