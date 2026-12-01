# Follow the ball between sparse human labels using only the current and previous pictures.

from __future__ import annotations

from collections import deque

import numpy as np
from scipy import ndimage

from rogernet.match_view.source import MatchFrame

MAX_OBSERVATION_AGE_S = 0.25
MAX_PAIR_GAP_S = 0.35
TRAIL_S = 0.65


def in_frame(point: np.ndarray) -> bool:
    return point.shape == (2,) and bool(np.all((point >= 0) & (point <= 1)))


def ball_motion(now, samples, scene_start_s=-np.inf):
    """Get the current normalized xy and image velocity using a short visible prefix."""
    rows = np.asarray(samples, dtype=float)
    if rows.size == 0:
        return None, None
    if rows.ndim != 2 or rows.shape[1] != 3:
        raise ValueError("Each ball sample must contain (time_s, x, y)")
    start = max(scene_start_s, now - MAX_OBSERVATION_AGE_S - MAX_PAIR_GAP_S)
    recent = rows[(rows[:, 0] >= start) & (rows[:, 0] <= now)]
    valid = np.all((recent[:, 1:] >= 0) & (recent[:, 1:] <= 1), axis=1)
    if not len(recent) or not valid[-1]:
        return None, None
    latest = recent[-1]
    age = now - latest[0]
    if age > MAX_OBSERVATION_AGE_S:
        return None, None
    if len(recent) < 2 or not valid[-2]:
        return (latest[1:] if age == 0 else None), None
    previous = recent[-2]
    dt = latest[0] - previous[0]
    if not 0 < dt <= MAX_PAIR_GAP_S:
        return (latest[1:] if age == 0 else None), None
    velocity = (latest[1:] - previous[1:]) / dt
    point = latest[1:] + velocity * age
    return (point, velocity) if in_frame(point) else (None, None)


def _moving_ball(rgb, previous, last, expected, dt):
    """Find a compact moving yellow-green patch near the last fix in this frame."""
    h, w = rgb.shape[:2]
    scale = np.array([w, h])
    x, y = last * scale
    # Keep both ends of a possible bounce/racket reversal in the search area.
    radius = max(8, round(h * min(0.13, 0.02 + 1.8 * dt)))
    left, top = max(0, int(x) - radius), max(0, int(y) - radius)
    window = np.s_[top : min(h, int(y) + radius + 1), left : min(w, int(x) + radius + 1)]
    patch = rgb[window].astype(np.int16)
    r, g, b = np.moveaxis(patch, -1, 0)
    change = patch - previous[window]
    brightened = np.maximum(change[:, :, 0], change[:, :, 1])
    # Pair colour with positive frame difference to reject static court paint and signage.
    mask = (r > 104) & (g > 135) & (g - b > 21) & (2 * r - b > 110) & (brightened > 16)
    components, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    expected_px = expected * scale - (left, top)
    best = None
    best_score = 0.0
    for label, bounds in enumerate(ndimage.find_objects(components), start=1):
        if bounds is None:
            continue
        ys, xs = bounds
        if max(ys.stop - ys.start, xs.stop - xs.start) > max(8, h * 0.035):
            continue
        member = components[bounds] == label
        count = member.sum()
        if not max(2, round(3 * (h / 1080) ** 2)) <= count <= max(16, h * h * 0.00032):
            continue
        yy, xx = np.nonzero(member)
        centre = np.array([xx.mean() + xs.start, yy.mean() + ys.start])
        distance = np.linalg.norm(centre - expected_px)
        strength = np.mean(brightened[bounds][member]) * min(1, count / max(4, h / 100))
        score = strength / (1 + (distance / max(5, 0.025 * h)) ** 2)
        if score > max(12, best_score):
            best_score = score
            best = (centre + (left, top)) / scale
    return best


class BallTracker:
    """Human labels re-anchor frame-local tracking. Explicit misses end the trail."""

    def __init__(self):
        self.fixes = deque()
        self.trail = deque()
        self.last_label = -np.inf
        self.previous_rgb = None

    def advance(self, frame: MatchFrame):
        now = frame.time_s
        h, w = frame.rgb.shape[:2]
        if frame.reset or (frame.annotated and frame.ball_xy is None):
            self.fixes.clear()
            self.trail.clear()
            self.last_label = -np.inf
        if now - self.last_label > MAX_OBSERVATION_AGE_S:
            self.fixes.clear()
            self.trail.clear()
        while self.fixes and now - self.fixes[0][0] > MAX_OBSERVATION_AGE_S + MAX_PAIR_GAP_S:
            self.fixes.popleft()
        point, velocity = ball_motion(now, self.fixes)
        fix = None
        if frame.ball_xy is not None:
            fix = np.asarray(frame.ball_xy) / [w, h]
            self.last_label = now
        elif self.fixes and self.previous_rgb is not None:
            t, x, y = self.fixes[-1]
            last = np.array([x, y])
            fix = _moving_ball(
                frame.rgb, self.previous_rgb, last, last if point is None else point, now - t
            )
        if fix is not None:
            # Once the ball reappears, draw the observed interval directly. Otherwise
            # the yellow trail can keep an extrapolated spur past a bounce or return.
            while self.trail and self.fixes and self.trail[-1][0] > self.fixes[-1][0]:
                self.trail.pop()
            self.fixes.append((now, *fix))
            point, velocity = ball_motion(now, self.fixes)
        self.previous_rgb = frame.rgb
        if point is None:
            self.trail.clear()
        else:
            self.trail.append((now, *point))
        while self.trail and self.trail[0][0] < now - TRAIL_S:
            self.trail.popleft()
        trail_xy = np.array(self.trail, dtype=float).reshape(-1, 3)[:, 1:]
        source = (
            "missing" if point is None else ("label" if frame.ball_xy is not None else "estimated")
        )
        return point, velocity, source, trail_xy
