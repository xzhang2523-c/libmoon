"""Check the two prebuilt packages in a repository checkout, without extracting them."""

import argparse
import hashlib
from pathlib import Path, PurePosixPath
import tarfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def safe(name):
    path = PurePosixPath(name)
    check(not path.is_absolute() and ".." not in path.parts and "\\" not in name, name)
    check(path.suffix.lower() not in {".csv", ".pth", ".pt", ".ckpt", ".pyc", ".pkl"}, name)
    check(not set(path.parts) & {".git", "build", "dist", "packages", "__pycache__"}, name)


def checkout(name):
    data = (ROOT / name).read_bytes()
    return data if name.endswith(".npz") else data.replace(b"\r\n", b"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "packages")
    parser.add_argument("--create-manifest", action="store_true",
                        help="Create SHA256SUMS after checking a new build in an empty output directory")
    args = parser.parse_args()
    output = args.directory.resolve()
    wheel_path = output / "libmoon-0.2.2-py3-none-any.whl"
    source_path = output / "libmoon-0.2.2.tar.gz"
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
    with zipfile.ZipFile(wheel_path) as wheel:
        names = wheel.namelist()
        check(len(names) == len(set(names)), "Duplicate wheel entry")
        for name in names:
            safe(name)
            check(name.startswith(("libmoon/", "libmoon-0.2.2.dist-info/")), name)
        check(files == {x for x in names if x.startswith("libmoon/")}, "Wheel file set differs")
        for name in files:
            check(wheel.read(name) == checkout(name), f"Wheel mismatch for {name}")
        licenses = [n for n in names if n.endswith("/LICENSE")]
        check(len(licenses) == 1 and wheel.read(licenses[0]) == checkout("LICENSE"), "License")
    required = files | {"README.md", "LICENSE", "setup.py", "MANIFEST.in", "pyproject.toml",
                        "pytest.ini", "requirements-ci.txt"}
    for folder in ("academic", "docs", "results", "scripts", "examples", "tests", "constraints", "research"):
        for p in (ROOT / folder).rglob("*"):
            # MANIFEST.in ships result reports and JSON, leaving raw run arrays in the checkout.
            if folder == "results" and p.suffix == ".npz":
                continue
            if p.is_file() and p.suffix in {".py", ".md", ".txt", ".json", ".npz"}:
                required.add(p.relative_to(ROOT).as_posix())
    required.update(p.relative_to(ROOT).as_posix()
                    for p in (ROOT / ".github/workflows").glob("*.yml"))
    seen = set()
    with tarfile.open(source_path, "r:gz") as tar:
        for m in tar:
            safe(m.name)
            if m.isdir():
                continue
            check(m.isfile() and m.name.startswith("libmoon-0.2.2/"), m.name)
            name = m.name.split("/", 1)[1]
            check(name not in seen, name)
            seen.add(name)
            if name in required:
                check(tar.extractfile(m).read() == checkout(name), f"Source mismatch for {name}")
            else:
                check(name in {"PKG-INFO", "setup.cfg"} or name.startswith("libmoon.egg-info/"), f"Unexpected source member {name}")
    check(required <= seen, f"Missing source files {sorted(required - seen)}")
    if args.create_manifest:
        with manifest.open("x", encoding="ascii", newline="\n") as fp:
            fp.write("\n".join(expected) + "\n")
    print(f"PASS both SHA-256 sums, {len(files)} library files, {len(required)} source files")


if __name__ == "__main__":
    main()
