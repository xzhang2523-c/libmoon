"""Opt-in preparation of the public FMOL datasets outside the checkout."""

import argparse
import gzip
import hashlib
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request


DIGITS = {
    "MNIST": ("https://storage.googleapis.com/cvdf-datasets/mnist", (
        "f68b3c2dcbeaaa9fbdd348bbdeb94873", "d53e105ee54ea40749a09fcbcd1e9432",
        "9fb629c4189551a2d022fa330f9573f3", "ec29112dd5afa0611ce80d1b7f02629c")),
    "FashionMNIST": ("https://storage.googleapis.com/tensorflow/tf-keras-datasets", (
        "8d4fb7e6c68d591d4c3dfef9ec88bf0d", "25c81989df183df01b3e8a0aad5dffbe",
        "bef4ecab320f06d8554ea6380940ec79", "bb300cfdad3c16e7a12a480ee83cd310")),
}
FILES = ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
         "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")


def fetch(url, digest, target):
    # Compare the dataset publisher's checksums before decoding any content.
    with urllib.request.urlopen(url, timeout=90) as source, target.open("wb") as out:
        shutil.copyfileobj(source, out)
    with target.open("rb") as source:
        checksum = hashlib.file_digest(source, lambda: hashlib.md5(usedforsecurity=False))
        if checksum.hexdigest() != digest:
            raise ValueError(f"Corrupt download from {url}")


def prepare(name, root):
    dest = root / name
    required = ["train.bin", "test.bin"] if name == "cifar-100-binary" else [
        f"raw/{filename}" for filename in FILES]
    if all((dest / member).is_file() for member in required):
        return
    if dest.exists():
        raise FileExistsError(f"Incomplete dataset at {dest}. Use an empty data directory.")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp) / name
        staging.mkdir()
        archive = Path(tmp) / "download"
        if name == "cifar-100-binary":
            fetch("https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz",
                  "03b5dce01913d631647c71ecec9e9cb8", archive)
            with tarfile.open(archive, "r:gz") as contents:
                for member in required:
                    with contents.extractfile(f"{name}/{member}") as f, (staging / member).open("wb") as out:
                        shutil.copyfileobj(f, out)
        else:
            (staging / "raw").mkdir()
            base, hashes = DIGITS[name]
            for filename, digest in zip(FILES, hashes):
                fetch(f"{base}/{filename}.gz", digest, archive)
                with gzip.open(archive) as f, (staging / "raw" / filename).open("wb") as out:
                    shutil.copyfileobj(f, out)
        staging.rename(dest)


if __name__ == "__main__":
    datasets = {"FMOL-MULTIMNIST": ["MNIST"], "FMOL-2MNIST-FMNIST": ["MNIST", "FashionMNIST"],
                "FMOL-CIFAR100": ["cifar-100-binary"]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", type=str.upper, choices=datasets, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    args.data_root.mkdir(parents=True, exist_ok=True)
    for dataset in datasets[args.problem]:
        prepare(dataset, args.data_root)
        print(f"Ready: {args.data_root / dataset}")
