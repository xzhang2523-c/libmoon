"""Local data adapters for the federated image tasks. No network access."""

from pathlib import Path
import struct

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


class ImageTasks(Dataset):
    """Images are uint8 CHW tensors or paths to aligned CelebA images."""

    def __init__(self, images, targets):
        self.images = images
        self.targets = torch.as_tensor(targets, dtype=torch.long)
        if not len(images) or self.targets.ndim != 2 or len(images) != len(self.targets):
            raise ValueError("Expected one row of task labels per image")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]
        if isinstance(image, Path):
            from PIL import Image

            with Image.open(image) as src:
                rgb = src.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
                image = torch.from_numpy(np.array(rgb)).permute(2, 0, 1)
        return image.float() / 255, self.targets[index]


def _digits(root, folder, split):
    prefix = "train" if split == "train" else "t10k"
    directory = root / folder / "raw"
    with (directory / f"{prefix}-images-idx3-ubyte").open("rb") as f:
        magic, size, height, width = struct.unpack(">4I", f.read(16))
        images = np.fromfile(f, dtype=np.uint8)
    with (directory / f"{prefix}-labels-idx1-ubyte").open("rb") as f:
        header = struct.unpack(">2I", f.read(8))
        labels = np.fromfile(f, dtype=np.uint8)
    if ((magic, height, width) != (2051, 28, 28) or header != (2049, size)
            or len(labels) != size or len(images) != 784 * size or np.any(labels > 9)):
        raise ValueError(f"Invalid {folder} IDX files")
    return torch.from_numpy(images.reshape(size, 28, 28)), torch.from_numpy(labels)


def _celeba(root, split):
    directory = root / "celeba"
    code = {"train": "0", "test": "2"}[split]
    with (directory / "list_eval_partition.txt").open() as f:
        keep = {name for name, part in map(str.split, f) if part == code}
    paths, labels = [], []
    with (directory / "list_attr_celeba.txt").open() as f:
        next(f)  # count
        if len(next(f).split()) != 40:
            raise ValueError("Expected the 40 original CelebA attributes")
        for line in f:
            name, *values = line.split()
            if name in keep:
                if len(values) != 40 or not set(values) <= {"-1", "1"}:
                    raise ValueError("Invalid CelebA attributes")
                paths.append(directory / "img_align_celeba" / name)
                labels.append([int(value == "1") for value in values])
                keep.remove(name)
    if keep:
        raise ValueError("Missing CelebA annotations")
    return ImageTasks(paths, labels)


def load_images(problem, root, split):
    if split not in ("train", "test"):
        raise ValueError("split must be train or test")
    root = Path(root)
    if problem.problem_name == "FMOL-CELEBA":
        return _celeba(root, split)
    if problem.problem_name == "FMOL-CIFAR100":
        # Official binary format stores coarse, fine, then the R, G and B planes.
        raw = np.fromfile(root / "cifar-100-binary" / f"{split}.bin", dtype=np.uint8)
        rows = torch.from_numpy(raw.reshape(-1, 3074))
        if (rows[:, 0] >= 20).any() or (rows[:, 1] >= 100).any():
            raise ValueError("Invalid CIFAR-100 label")
        return ImageTasks(rows[:, 2:].reshape(-1, 3, 32, 32), rows[:, [1, 0]])

    digits, labels = _digits(root, "MNIST", split)
    rng = torch.Generator().manual_seed(problem.seed + int(split == "test"))
    order = torch.randperm(len(digits), generator=rng)
    targets = [labels, labels[order]]
    if problem.n_obj == 2:
        # A concrete, deterministic overlay convention for Appendix H.1.
        small = F.interpolate(digits[:, None], size=20, mode="bilinear", align_corners=False)
        images = torch.maximum(F.pad(small, (0, 8, 0, 8)), F.pad(small[order], (8, 0, 8, 0)))
    else:
        clothes, clothing = _digits(root, "FashionMNIST", split)
        if len(digits) != len(clothes):
            raise ValueError("MNIST and Fashion-MNIST must have the same split sizes")
        third = torch.randperm(len(clothes), generator=rng)
        images = torch.stack([digits, digits[order], clothes[third]], 1)
        targets.append(clothing[third])
    return ImageTasks(images, torch.stack(targets, 1))
