# ------------------------------------------------------------
# court.py — the tennis court in metres (ITF Rules of Tennis, court dimensions).
#
# Court frame: origin = centre of the net on the ground, x along the court, y across, z up.
#   baselines        x = ±11.885
#   service lines    x = ±6.40
#   singles lines    y = ±4.115      doubles lines y = ±5.485
#   net height       0.914 m at the centre, 1.07 m at the posts (y = ±6.40 for a doubles net;
#                    we use a straight line between them — an approximation of the sagging cord)
# Players may run OUTSIDE these lines: nothing here clamps player positions.
# ------------------------------------------------------------

from __future__ import annotations

import numpy as np

BASELINE_X = 11.885
SERVICE_X = 6.40
SINGLES_Y = 4.115
DOUBLES_Y = 5.485
NET_CENTRE_H = 0.914
NET_POST_H = 1.07
NET_POST_Y = 6.40


def net_height(y: np.ndarray | float) -> np.ndarray:
    """Height of the top of the net (m) at lateral position y."""
    return NET_CENTRE_H + (NET_POST_H - NET_CENTRE_H) * np.clip(np.abs(y) / NET_POST_Y, 0.0, 1.0)


def in_singles_half(x: float, y: float, side: int) -> bool:
    """Is a bounce at (x, y) inside the singles court on `side` (-1 = near/A, +1 = far/B)?"""
    return bool(side * x > 0 and abs(x) <= BASELINE_X and abs(y) <= SINGLES_Y)


def side_of(x: float) -> int:
    """-1 for the near half (Player A), +1 for the far half (Player B)."""
    return -1 if x < 0 else 1


def court_segments() -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Line segments ((x0, y0), (x1, y1)) of the painted court, for drawing."""
    B, S, D, Sv = BASELINE_X, SINGLES_Y, DOUBLES_Y, SERVICE_X
    segs = [((-B, -D), (B, -D)), ((-B, D), (B, D)), ((-B, -S), (B, -S)), ((-B, S), (B, S)),
            ((-B, -D), (-B, D)), ((B, -D), (B, D)), ((-Sv, -S), (-Sv, S)), ((Sv, -S), (Sv, S)),
            ((-Sv, 0.0), (Sv, 0.0))]
    return segs
