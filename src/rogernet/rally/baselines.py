# ------------------------------------------------------------
# baselines.py — simple joint forecasts every learned model must beat (same 1.0 s prefix).
#
#   constant_velocity   each of ball, A, B keeps the velocity of a straight-line fit to its
#                       detections in the last 0.2 s (the ball ignores gravity: a deliberately
#                       naive baseline)
#   procedural          the procedural event rollout (procedural.py) started from the state
#                       estimated from THIS window's prefix only; K = 3 unweighted scenarios.
#                       Slow (physics + planning per window), so it is scored on a declared
#                       subset of test windows; all methods are also reported on that subset.
#                       If the state cannot be estimated (e.g. the ball was just hit), the
#                       window is reported as "procedural unavailable", not silently filled.
# Output layout matches the networks: {agent: (W, K, H, d)} in metres.
# ------------------------------------------------------------

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from rogernet.rally.dataset import AGENTS
from rogernet.rally.estimate import estimate_state
from rogernet.rally.procedural import procedural_candidates
from rogernet.rally.world import WorldConfig


def constant_velocity(w: dict, fps: float, H: int, window_s: float = 0.2) -> dict[str, np.ndarray]:
    P = w["ball_mask"].shape[1]
    tau = np.arange(-P + 1, 1) / fps
    fut = np.arange(1, H + 1) / fps
    out = {}
    for k in AGENTS:
        obs, m = w[f"{k}_obs"].astype(np.float64), w[f"{k}_mask"]
        recent = m & (tau >= -window_s)[None]
        W, d = obs.shape[0], obs.shape[2]
        pred = np.zeros((W, 1, H, d))
        for i in range(W):
            idx = np.where(recent[i])[0]
            if len(idx) >= 2:
                A = np.stack([np.ones(len(idx)), tau[idx]], 1)
                coef, *_ = np.linalg.lstsq(A, obs[i, idx], rcond=None)
                p0, v = coef[0], coef[1]
            else:
                vis = np.where(m[i])[0]
                p0, v = (obs[i, vis[-1]] if len(vis) else np.zeros(d)), np.zeros(d)
            pred[i, 0] = p0 + fut[:, None] * v
        out[k] = pred
    return out


def _proc_one(args):
    i, wi, fps, H, K, seed, cfg = args
    P = len(wi["ball_mask"])
    t = wi["t0"] + np.arange(-P + 1, 1) / fps
    obs = {k: wi[f"{k}_obs"].astype(np.float64) for k in AGENTS}
    obs.update({f"{k}_mask": wi[f"{k}_mask"] for k in AGENTS})
    est = estimate_state(t, obs, P - 1, cfg.ball, cfg.player)
    if not est.ok:
        return i, None
    out = np.zeros((K, H, 7))
    for kk, (_, roll, _) in enumerate(procedural_candidates(est, cfg, K=K, seed=seed, max_contacts=3,
                                                            horizon_s=H / fps)):
        def grid(a):
            a = a[1: H + 1]
            return np.concatenate([a, np.repeat(a[-1:], H - len(a), 0)]) if len(a) < H else a
        out[kk] = np.concatenate([grid(roll.ball), grid(roll.players["A"]), grid(roll.players["B"])], 1)
    return i, out


def procedural(w: dict, idx: np.ndarray, fps: float, H: int, K: int = 3, seed: int = 0,
               cfg: WorldConfig = WorldConfig(), workers: int | None = None):
    """Procedural K-scenario forecasts for windows `idx`. Returns (ok_idx, {agent: (n, K, H, d)})."""
    keys = [k for k in w if not k.startswith("fut_")]
    jobs = [(int(i), {k: w[k][i] for k in keys}, fps, H, K, seed, cfg) for i in idx]
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_proc_one, jobs, chunksize=16))
    ok = np.array([i for i, r in res if r is not None], int)
    arr = np.stack([r for _, r in res if r is not None]) if len(ok) else np.zeros((0, K, H, 7))
    return ok, {"ball": arr[..., 0:3], "A": arr[..., 3:5], "B": arr[..., 5:7]}
