# Shared checkpoint, input handling and scoring for three-to-five-second ball studies.
import json
from pathlib import Path

import numpy as np
import torch

from rogernet.experiments.native_export import NativeForecast
from rogernet.experiments.native_v2 import restore

SIZE = torch.tensor([1920.0, 1080.0])
RUN = Path("runs/m2_racketvision_long_v2_position/20261201-130324-126794_seed0")


def load(folder):
    x = torch.from_numpy(np.fromfile(folder / "input.f32", dtype="f4").reshape(-1, 8, 4))
    old = np.fromfile(folder / "native.f32", dtype="f4").reshape(-1, 7, 2)[:, 4:] * SIZE.numpy()
    with np.load(folder / "labels.npz") as f:
        y, m, g = f["y"][:, 4:], f["mask"][:, 4:], f["group"]
    if (
        len(x) != len(y)
        or not torch.isfinite(x).all()
        or (x[:, :, 3] > 0).any()
        or not np.isfinite(y[m]).all()
    ):
        raise ValueError("Invalid observed history or target")
    return x, old, y, m, g


def flip(x):
    # Keep missing and padded rows unchanged. Reflect the entire observed prefix together.
    return torch.cat(
        [torch.where(x[..., 2:3] > 0.5, 1 - x[..., :1], x[..., :1]), x[..., 1:]], dim=-1
    )


def wrapper():
    model, norm, sha = restore(RUN)
    module = NativeForecast(model, norm, SIZE.numpy())
    module.forecaster = model  # Keep the trainable source transformer, before Core ML lowering.
    return module, sha


@torch.no_grad()
def predictions(module, x, mirror=False):
    module.eval()

    def apply(b):
        raw = module(b)[:, 4:]
        if mirror:
            other = module(flip(b))[:, 4:]
            raw = (raw + torch.stack((1 - other[..., 0], other[..., 1]), dim=-1)) / 2
        return raw * SIZE

    return torch.cat([apply(b) for b in x.split(512)]).numpy()


def score(pred, truth, mask):
    err = np.linalg.norm(pred - truth, axis=-1)
    return np.array([np.mean(err[mask[:, k], k]) for k in range(3)])


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def passes_gate(old, new):
    return bool(new.mean() <= old.mean() * 0.98 and new[0] < old[0] and np.all(new <= 1.02 * old))
