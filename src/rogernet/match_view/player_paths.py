# Read source-frame foot marks and forecast one second of player motion in image coordinates.
from __future__ import annotations

import csv
from collections import deque
from pathlib import Path

import numpy as np

_PLAYERS = ("near", "far")
_EPS_S = 1e-9
_HISTORY_S = 0.65
_MAX_AGE_S = 0.25
_MIN_SPAN_S = 0.12
_MAX_SPEED = 0.55  # Euclidean speed after scaling x by width and y by height, per second.
_DECAY_S = 0.5
LEAD_S = np.linspace(0.0, 1.0, 31)


def read_player_marks(path: Path, size, n_frames: int) -> dict:
    """Map original frame indices to (near, far) normalized foot points; blank pairs mean unseen."""
    dimensions = np.asarray(size, dtype=float)
    if dimensions.shape != (2,) or not np.all(np.isfinite(dimensions) & (dimensions > 0)):
        raise ValueError("Player marks require a positive source width and height.")
    fields = {"frame"} | {f"{side}_{axis}_px" for side in _PLAYERS for axis in ("x", "y")}
    marks = {}
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not fields.issubset(reader.fieldnames or ()):
            raise ValueError("Expected frame, near_x_px, near_y_px, far_x_px and far_y_px.")
        for row in reader:
            index = int(row["frame"])
            if index in marks or not 0 <= index < n_frames:
                raise ValueError(f"Invalid or duplicate player frame {index}.")
            pair = []
            for side in _PLAYERS:
                x, y = row[f"{side}_x_px"], row[f"{side}_y_px"]
                if x == "" and y == "":
                    pair.append(None)
                    continue
                if not x or not y:
                    raise ValueError(f"Incomplete {side} foot mark on frame {index}.")
                point = np.array([float(x), float(y)]) / dimensions
                if not np.all((0 <= point) & (point < 1)):
                    raise ValueError(f"{side} foot mark outside the image on frame {index}.")
                pair.append(point)
            marks[index] = tuple(pair)
    return marks


def player_forecast(history, now: float) -> np.ndarray | None:
    """Extrapolate one player's feet at 31 equally spaced times from now to now + 1 s.

    Input rows are time-ordered (seconds, normalized xy or None). A path can leave the image.
    The fit stays fixed between marks, so an intermediate frame advances along the same path.
    """
    recent = deque()
    for t, point in history:
        if t > now:
            break
        if point is None:
            recent.clear()
            continue
        while recent and t - recent[0][0] > _HISTORY_S + _EPS_S:
            recent.popleft()
        recent.append((t, point))
    if len(recent) < 2:
        return None
    last_t, last_xy = recent[-1]
    if now - last_t > _MAX_AGE_S + _EPS_S or last_t - recent[0][0] < _MIN_SPAN_S - _EPS_S:
        return None

    times, points = zip(*recent, strict=True)
    centered_t = np.asarray(times) - np.mean(times)
    xy = np.asarray(points, dtype=float)
    velocity = centered_t @ (xy - xy.mean(axis=0)) / (centered_t @ centered_t)
    speed = np.linalg.norm(velocity)
    if speed > _MAX_SPEED:
        velocity *= _MAX_SPEED / speed

    # Integrate v(t) = v(0) exp(-t / 0.5) from the last observation, including its age.
    elapsed_s = (now - last_t) + LEAD_S
    travel_seconds = -_DECAY_S * np.expm1(-elapsed_s / _DECAY_S)
    return np.asarray(last_xy) + travel_seconds[:, None] * velocity
