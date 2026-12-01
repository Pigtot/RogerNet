# ------------------------------------------------------------
# sensor.py — the fake "camera + tracker" for synthetic rallies.
#
# The forecaster never sees the simulator's truth. It sees a noisy, gappy copy taken from the
# SAME frames for all three objects (ball, Player A, Player B), with a visibility mask:
#   ball    3 cm noise per axis, 10% of frames missed (fast small object)
#   players 5 cm noise per axis,  3% of frames missed
# Missing detections are NaN + mask = False, never (0, 0). The synthetic sensor produces no
# detector confidence score, so confidence is recorded as UNAVAILABLE (not invented).
# ------------------------------------------------------------

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from rogernet.rally.world import PLAYERS, Rally


@dataclass(frozen=True)
class RallySensor:
    ball_noise_m: float = 0.03
    ball_dropout: float = 0.10
    player_noise_m: float = 0.05
    player_dropout: float = 0.03

    def as_dict(self) -> dict:
        return asdict(self)


def observe_rally(rally: Rally, sensor: RallySensor, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Return {"ball": (T,3), "ball_mask": (T,), "A": (T,2), "A_mask", "B", "B_mask"} (NaN = missing)."""
    T = len(rally.t)
    out = {}
    ball = rally.ball + rng.normal(0, sensor.ball_noise_m, (T, 3))
    m = rng.random(T) >= sensor.ball_dropout
    ball[~m] = np.nan
    out["ball"], out["ball_mask"] = ball, m
    for k in PLAYERS:
        p = rally.players[k] + rng.normal(0, sensor.player_noise_m, (T, 2))
        pm = rng.random(T) >= sensor.player_dropout
        p[~pm] = np.nan
        out[k], out[f"{k}_mask"] = p, pm
    return out
