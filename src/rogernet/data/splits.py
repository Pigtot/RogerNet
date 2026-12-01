# ------------------------------------------------------------
# splits.py — decide which WHOLE trajectories are for training, tuning, testing.
#
# Why before windowing? One flight cut into overlapping windows gives
# near-identical examples. If some went to training and some to testing,
# the test would secretly contain training data ("leakage"). So we split
# by trajectory id first, then cut windows inside each split.
# ------------------------------------------------------------

from __future__ import annotations

import numpy as np


def split_ids(ids: np.ndarray, rng: np.random.Generator, frac=(0.70, 0.15, 0.15)) -> dict[str, np.ndarray]:
    perm = rng.permutation(ids)
    n_tr = round(frac[0] * len(ids))
    n_va = round(frac[1] * len(ids))
    out = {"train": np.sort(perm[:n_tr]), "val": np.sort(perm[n_tr:n_tr + n_va]),
           "test": np.sort(perm[n_tr + n_va:])}
    assert not (set(out["train"]) & set(out["val"]) or set(out["train"]) & set(out["test"])
                or set(out["val"]) & set(out["test"]))
    return out
