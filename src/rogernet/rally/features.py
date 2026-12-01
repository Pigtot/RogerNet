# ------------------------------------------------------------
# features.py — joint windows → network inputs/targets (framework-neutral NumPy).
#
# One TOKEN per prefix frame (the frame embedding), 11 numbers:
#   ball x/12, y/6, z/2      (0 if not detected)   + ball visible flag (1/0)
#   A    x/12, y/6           (0 if not detected)   + A visible flag
#   B    x/12, y/6           (0 if not detected)   + B visible flag
#   time relative to t0 ÷ prefix length (≈ −1 … 0)
# The divisors are fixed court sizes (metres), not fitted to data. A missing detection is
# flag 0 — never a real position (0, 0).
# TARGETS: each agent's future displacement from ITS last detected prefix position, divided
# by one scale per agent (fitted on the TRAINING split only; isotropic, so distances keep
# their meaning). Layout of the 7 target numbers: ball dx dy dz | A dx dy | B dx dy.
# ------------------------------------------------------------

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from rogernet.rally.dataset import AGENTS, DIMS

N_IN = 11
POS_DIV = {"ball": np.array([12.0, 6.0, 2.0], np.float32), "A": np.array([12.0, 6.0], np.float32),
           "B": np.array([12.0, 6.0], np.float32)}
SLICES = {"ball": slice(0, 3), "A": slice(3, 5), "B": slice(5, 7)}
N_OUT = 7


def last_visible(obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(W, d) most recent detected position per window (NaN if never detected)."""
    idx = mask.shape[1] - 1 - np.argmax(mask[:, ::-1], axis=1)
    out = obs[np.arange(len(idx)), idx].copy()
    out[~mask.any(axis=1)] = np.nan
    return out


@dataclass
class JointNormalizer:
    scale: dict          # agent -> metres
    prefix_s: float

    @classmethod
    def fit(cls, w: dict, prefix_s: float) -> JointNormalizer:
        sc = {}
        for k in AGENTS:
            a = last_visible(w[f"{k}_obs"], w[f"{k}_mask"])
            d = w[f"fut_{k}_obs"] - a[:, None]
            m = w[f"fut_{k}_mask"] & ~np.isnan(d[..., 0])
            sc[k] = float(np.sqrt(np.nanmean((d[m] ** 2).sum(-1) / DIMS[k])))
        return cls(sc, prefix_s)

    def as_dict(self) -> dict:
        return asdict(self)


def anchors(w: dict) -> dict[str, np.ndarray]:
    return {k: last_visible(w[f"{k}_obs"], w[f"{k}_mask"]) for k in AGENTS}


def inputs(w: dict, prefix_s: float, hide: tuple[str, ...] = ()) -> np.ndarray:
    """(W, P, 11) float32. `hide` = agents whose whole history is removed (input-removal tests)."""
    W, P = w["ball_mask"].shape
    parts = []
    for k in AGENTS:
        m = w[f"{k}_mask"] & (k not in hide)
        pos = np.nan_to_num(w[f"{k}_obs"] / POS_DIV[k]) * m[..., None]
        parts += [pos, m[..., None].astype(np.float32)]
    t = (np.arange(-P + 1, 1, dtype=np.float32) / (P - 1))[None, :, None] * np.ones((W, 1, 1), np.float32)
    x = np.concatenate(parts + [t], axis=-1).astype(np.float32)
    assert x.shape[-1] == N_IN
    return x


def targets(w: dict, norm: JointNormalizer) -> tuple[np.ndarray, np.ndarray]:
    """y (W, H, 7) normalised displacements (training targets = noisy future detections),
    y_mask (W, H, 3) which agent-steps were detected."""
    an = anchors(w)
    ys, ms = [], []
    for k in AGENTS:
        d = (w[f"fut_{k}_obs"] - an[k][:, None]) / norm.scale[k]
        m = w[f"fut_{k}_mask"] & ~np.isnan(d[..., 0])
        ys.append(np.nan_to_num(d))
        ms.append(m)
    return np.concatenate(ys, -1).astype(np.float32), np.stack(ms, -1).astype(np.float32)


def to_metres(mu: np.ndarray, an: dict[str, np.ndarray], norm: JointNormalizer) -> dict[str, np.ndarray]:
    """mu (W, K, H, 7) normalised → {"ball": (W, K, H, 3), "A": (W, K, H, 2), "B": ...} metres."""
    return {k: mu[..., SLICES[k]] * norm.scale[k] + an[k][:, None, None] for k in AGENTS}
