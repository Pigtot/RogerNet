# ------------------------------------------------------------
# dataset.py — synthetic rallies → causal (prefix → future) windows for the joint model.
#
# 1. simulate N whole rallies in parallel (one process per CPU core; rally i always uses the
#    random stream (seed, i), so the result does not depend on the number of processes)
# 2. a noisy, gappy sensor copy of each rally (sensor.py)
# 3. split WHOLE RALLIES into train / val / test before cutting windows (no leakage)
# 4. windows: cutoff every `stride_s`; the prefix (1.0 s, times ≤ t0) holds ball + both players
#    from the SAME frames with visibility masks; the future (1.0 s) is the answer key:
#      future_obs/future_mask  noisy detections (training targets)
#      future_true             simulated truth (scoring only)
#    plus, per window, how many TRUE racket contacts fall inside each horizon (for the
#    "before contact" vs "crosses a contact" split) — metadata only, never a model input.
# ------------------------------------------------------------

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from rogernet.rally.sensor import RallySensor, observe_rally
from rogernet.rally.world import PLAYERS, Rally, WorldConfig, simulate_rally

AGENTS = ("ball", "A", "B")
DIMS = {"ball": 3, "A": 2, "B": 2}


@dataclass(frozen=True)
class JointWindowSpec:
    fps: float = 50.0
    prefix_s: float = 1.0
    horizon_s: float = 1.0
    stride_s: float = 0.1
    min_ball_visible: int = 5        # need some ball detections in the prefix

    def steps(self) -> tuple[int, int, int]:
        return round(self.prefix_s * self.fps), round(self.horizon_s * self.fps), max(1, round(self.stride_s * self.fps))


def _sim_one(args):
    seed, i, cfg, sensor = args
    rally = simulate_rally(cfg, np.random.default_rng([seed, i]))
    obs = observe_rally(rally, sensor, np.random.default_rng([seed, i, 1]))
    return rally, obs


def simulate_many(n: int, seed: int, cfg: WorldConfig, sensor: RallySensor, workers: int | None = None,
                  offset: int = 0) -> list[tuple[Rally, dict]]:
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    jobs = [(seed, offset + i, cfg, sensor) for i in range(n)]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_sim_one, jobs, chunksize=8))


def split_rallies(n: int, rng: np.random.Generator, frac=(0.70, 0.15, 0.15)) -> dict[str, np.ndarray]:
    perm = rng.permutation(n)
    a, b = round(frac[0] * n), round((frac[0] + frac[1]) * n)
    return {"train": np.sort(perm[:a]), "val": np.sort(perm[a:b]), "test": np.sort(perm[b:])}


def make_windows(rallies: list[tuple[Rally, dict]], ids: np.ndarray, spec: JointWindowSpec,
                 report_h_s=(0.2, 0.5, 1.0)) -> dict[str, np.ndarray]:
    P, H, S = spec.steps()
    out: dict[str, list] = {k: [] for k in (
        "ball_obs", "ball_mask", "A_obs", "A_mask", "B_obs", "B_mask",
        "fut_ball_obs", "fut_ball_mask", "fut_A_obs", "fut_A_mask", "fut_B_obs", "fut_B_mask",
        "fut_ball_true", "fut_A_true", "fut_B_true", "rally", "cut", "t0", "contacts_within")}
    for rid in ids:
        rally, obs = rallies[int(rid)]
        L = len(rally.t)
        ct = np.array([e["t"] for e in rally.events if e["type"] == "contact"])
        for c in range(P - 1, L - H, S):
            pre, fut = slice(c - P + 1, c + 1), slice(c + 1, c + H + 1)
            if obs["ball_mask"][pre].sum() < spec.min_ball_visible:
                continue
            for k in AGENTS:
                out[f"{k}_obs"].append(obs[k][pre])
                out[f"{k}_mask"].append(obs[f"{k}_mask"][pre])
                out[f"fut_{k}_obs"].append(obs[k][fut])
                out[f"fut_{k}_mask"].append(obs[f"{k}_mask"][fut])
                truth = rally.ball if k == "ball" else rally.players[k]
                out[f"fut_{k}_true"].append(truth[fut])
            t0 = rally.t[c]
            out["rally"].append(int(rid))
            out["cut"].append(c)
            out["t0"].append(t0)
            out["contacts_within"].append([int(((ct > t0 + 1e-9) & (ct <= t0 + h + 1e-9)).sum()) for h in report_h_s])
    res = {}
    for k, v in out.items():
        a = np.asarray(v)
        res[k] = a.astype(np.float32) if a.dtype == np.float64 else a
    return res


__all__ = ["AGENTS", "DIMS", "PLAYERS", "JointWindowSpec", "make_windows", "simulate_many", "split_rallies"]
