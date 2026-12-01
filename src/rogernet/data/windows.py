# ------------------------------------------------------------
# windows.py — cut flights into (past → future) examples, causally.
#
# Tennis picture: pause the video at time t0. Everything you have seen so
# far (the last 0.4 s) is the PREFIX — the model's only input. The next
# 0.5 s is the FUTURE — hidden, used only as the answer key.
#
# Rules enforced here (brief, "Causality"):
#   * prefix samples have time ≤ t0; targets have time > t0
#   * no smoothing/interpolation across t0 — inputs are raw sensor values
#   * missing detections stay missing (NaN + mask), they are NOT (0,0,0)
#   * times are kept in seconds relative to t0 (negative = past)
# ------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WindowSpec:
    prefix_s: float = 0.40      # how much past the model sees
    horizon_s: float = 0.50     # how far ahead it must forecast
    stride_s: float = 0.06      # gap between consecutive cutoffs in one flight
    min_visible: int = 3        # need ≥ 3 detections in the prefix to say anything

    def steps(self, fps: float) -> tuple[int, int, int]:
        p = round(self.prefix_s * fps)
        h = round(self.horizon_s * fps)
        s = max(1, round(self.stride_s * fps))
        return p, h, s


def make_windows(pos_true: np.ndarray, vel_true: np.ndarray, obs: np.ndarray, mask: np.ndarray,
                 length: np.ndarray, ids: np.ndarray, fps: float, spec: WindowSpec,
                 keep_ids: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Return a dict of stacked arrays, one row per window (see keys below)."""
    P, H, S = spec.steps(fps)
    dt = 1.0 / fps
    rows = {k: [] for k in ("prefix_obs", "prefix_mask", "prefix_t", "future_obs", "future_mask",
                            "future_true", "future_t", "state_t0", "traj_id", "t0", "cut_index")}
    allowed = None if keep_ids is None else {int(i) for i in keep_ids}
    for n, tid in enumerate(ids):
        if allowed is not None and int(tid) not in allowed:
            continue
        L = int(length[n])
        for c in range(P - 1, L - H - 1 + 1, S):   # c = index of the cutoff sample (time t0)
            pre = slice(c - P + 1, c + 1)             # indices ≤ c  (past, including t0)
            fut = slice(c + 1, c + H + 1)             # indices > c  (future)
            pm = mask[n, pre]
            if pm.sum() < spec.min_visible:
                continue
            rows["prefix_obs"].append(obs[n, pre])
            rows["prefix_mask"].append(pm)
            rows["prefix_t"].append((np.arange(-P + 1, 1)) * dt)
            rows["future_obs"].append(obs[n, fut])
            rows["future_mask"].append(mask[n, fut])
            rows["future_true"].append(pos_true[n, fut])
            rows["future_t"].append(np.arange(1, H + 1) * dt)
            rows["state_t0"].append(np.concatenate([pos_true[n, c], vel_true[n, c]]))  # ORACLE only
            rows["traj_id"].append(int(tid))
            rows["t0"].append(c * dt)
            rows["cut_index"].append(c)
    return {k: np.asarray(v) for k, v in rows.items()}


def last_visible(prefix_obs: np.ndarray, prefix_mask: np.ndarray) -> np.ndarray:
    """Most recent detected position in each prefix (W, 3). Causal: uses only the prefix."""
    idx = prefix_mask.shape[1] - 1 - np.argmax(prefix_mask[:, ::-1], axis=1)
    return prefix_obs[np.arange(len(idx)), idx]
