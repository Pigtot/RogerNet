# ------------------------------------------------------------
# baselines.py — simple player-motion forecasts the transformer must beat (same 1.0 s prefix).
#
#   zero velocity      every joint stays where it is at t0 (a classic, strong short-term baseline
#                      in human-motion forecasting)
#   constant velocity  every joint keeps the velocity of a straight-line fit over the last 0.1 s
#   motion matching    nearest neighbours: find the 5 TRAINING windows whose recent motion
#                      (last 0.4 s of poses + velocity at t0, body-centred) looks most similar,
#                      and copy the average of what happened next (as displacements from t0).
#                      Game animation calls this "motion matching". Fitted on the training
#                      players of the fold only.
# Output: (W, H, 51) displacement in decimetres, like the networks.
# ------------------------------------------------------------

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors

from rogernet.motion.windows import TARGET_SCALE, MotionWindowSpec


def zero_velocity(w: dict, H: int) -> np.ndarray:
    return np.zeros((len(w["prefix"]), H, 51), np.float32)


def constant_velocity(w: dict, spec: MotionWindowSpec, H: int, fit_s: float = 0.1) -> np.ndarray:
    p = w["prefix"].reshape(len(w["prefix"]), w["prefix"].shape[1], -1).astype(np.float64)
    n = max(2, round(fit_s * spec.fps) + 1)
    tau = np.arange(-n + 1, 1) / spec.fps
    A = np.stack([np.ones(n), tau], 1)
    coef = np.linalg.lstsq(A, p[:, -n:].transpose(1, 0, 2).reshape(n, -1), rcond=None)[0]
    v = coef[1].reshape(len(p), -1)  # (W, 51) m/s
    fut = np.arange(1, H + 1)[None, :, None] / spec.fps
    return (fut * v[:, None] * TARGET_SCALE).astype(np.float32)


def _match_features(w: dict, spec: MotionWindowSpec) -> np.ndarray:
    p = w["prefix"]
    idx = [-1 - round(k * 0.1 * spec.fps) for k in range(5)]  # t0, −0.1 … −0.4 s
    pos = p[:, idx].reshape(len(p), -1)
    vel = (p[:, -1] - p[:, -2]).reshape(len(p), -1) * spec.fps * 0.1  # m per 0.1 s
    return np.concatenate([pos, vel], 1)


class MotionMatching:
    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, w_train: dict, y_train: np.ndarray, spec: MotionWindowSpec) -> MotionMatching:
        self.spec = spec
        self.nn = NearestNeighbors(n_neighbors=self.k).fit(_match_features(w_train, spec))
        self.y = y_train
        return self

    def predict(self, w: dict) -> np.ndarray:
        _, idx = self.nn.kneighbors(_match_features(w, self.spec))
        return self.y[idx].mean(1)
