"""Replay the 24 image checkpoints on CPU one preference at a time."""

import json

import numpy as np
import torch
from torch.nn import functional as F

from .train import DIGEST, METHODS, SEEDS, images, make_model


@torch.no_grad()
def replay(root, data):
    torch.set_num_threads(4)
    audits = {}
    for task in DIGEST:
        _, (x, y) = images(data, task, torch.device("cpu"))
        paths = sorted(root.glob(task + "-*.json"))
        assert len(paths) == len(METHODS) * len(SEEDS)
        for path in paths:
            record = json.loads(path.read_text())
            model = make_model(task, record["method"])
            record = record["standard"]
            model.load_state_dict(
                torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
            )
            sums, counts = [], []
            for weights in record["weights"]:
                layers, _ = model(torch.tensor([weights]))

                def fc(z, j):
                    return F.linear(z, layers[j][0][0], layers[j][1][0])

                pred = []
                for batch in x.split(1024):
                    for weight, bias in layers[:2]:
                        kernel = weight[0].reshape(len(weight[0]), -1, 5, 5)
                        batch = F.relu(F.max_pool2d(F.conv2d(batch, kernel, bias[0]), 2))
                    h = F.relu(fc(batch.flatten(1), 2))
                    pred.append(torch.stack([fc(F.relu(fc(h, j)), j + 1) for j in [3, 5]], 1))
                pred = torch.cat(pred)
                counts.append((pred.argmax(-1) == y).sum(0).tolist())
                sums.append(
                    [F.cross_entropy(pred[:, i].double(), y[:, i]).item() for i in range(2)]
                )
            audits[path.stem] = {
                "max_count_difference": int(np.max(np.abs(np.asarray(counts) - record["correct"]))),
                "max_ce_difference": float(np.max(np.abs(np.asarray(sums) - record["losses"]))),
            }
            print(path.stem, audits[path.stem], flush=True)
    return audits
