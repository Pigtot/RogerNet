# Forecast a timed ball track by retrieving one comparable exchange from training matches.
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

from rogernet.acquisition.inventory import rel
from rogernet.config import outputs_root
from rogernet.data.racketvision import RacketVisionRelease

# Samples are 50 ms apart. Interpolation is confined to historical training targets.
LEADS = np.linspace(0, 2, 41)
MAX_GAP = 0.35


@dataclass(frozen=True)
class BallTrajectory:
    cutoff_s: float
    lead_s: np.ndarray
    xy: np.ndarray
    turn_index: int
    source_clip: str
    source_time_s: float


def _prefix_feature(times, points, now, ball, velocity):
    """Encode location, approach over 0.2 seconds, and recent image velocity."""
    if not len(times) or now - times[-1] > 0.25 or now - times[0] < 0.10:
        return None
    if times[-1] < now:
        times = np.append(times, now)
        points = np.vstack((points, ball))
    past = np.column_stack(
        [np.interp(now - np.array([0.20, 0.10]), times, col) for col in points.T]
    )
    if velocity is None:
        velocity = (points[-1] - points[-2]) / (times[-1] - times[-2])
    return np.concatenate(
        (
            ball * [1.2, 1.35],
            ((ball - past) * [1.75, 1.9]).ravel(),
            np.asarray(velocity).clip(-2.5, 2.5) * 0.10,
        )
    )


def _one_turn(path):
    # A sustained change in screen direction is visible in a labelled path. It cannot
    # establish which frame was racket contact or whether a bounce happened.
    y = path[:, 1]
    sign = 1 if y[3] > y[0] else -1
    depth = sign * y
    turn = int(depth.argmax())
    if turn == 0 or turn == len(path) - 1:
        return None
    before, after = depth[: turn + 1], depth[turn:]
    if min(depth[turn] - depth[0], depth[turn] - depth[-1]) < 0.075:
        return None
    if (
        max(
            (np.maximum.accumulate(before) - before).max(),
            (after - np.minimum.accumulate(after)).max(),
        )
        > 0.08
    ):
        return None
    return turn


def _clip_examples(clip):
    times = clip.times_s[clip.label_frames]
    points = clip.label_xy / [clip.width, clip.height]
    segment = np.searchsorted(clip.cuts_s, times, side="right")
    good = np.isfinite(points).all(axis=1)
    # Neither feature windows nor historical continuations cross a cut, an explicit
    # invisible label, or a large gap without a human mark.
    breaks = (np.diff(times) > MAX_GAP) | (np.diff(segment) != 0) | ~good[:-1] | ~good[1:]
    for indices in np.split(np.arange(len(times)), np.flatnonzero(breaks) + 1):
        if len(indices) < 3 or not good[indices].all():
            continue
        t, p = times[indices], points[indices]
        if t[-1] - t[0] < LEADS[-1] + 0.1:
            continue
        curve = PchipInterpolator(t, p, axis=0)
        for i in range(1, len(t)):
            if t[i] + LEADS[-1] > t[-1]:
                break
            feat = _prefix_feature(t[: i + 1], p[: i + 1], t[i], p[i], None)
            path = curve(t[i] + LEADS)
            turn = _one_turn(path)
            if feat is not None and turn is not None:
                yield feat, path - path[0], turn, clip.clip_id, t[i]


def _build_library(release, path):
    def examples(pair):
        return list(_clip_examples(release.clip(*pair)))

    pairs = release.groups["train"]
    print(f"Fitting two-second trajectory library from {len(pairs)} training clips…", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [row for part in pool.map(examples, pairs) for row in part]
    if not rows:
        raise ValueError("No continuous two-second ball tracks found in the training matches.")
    features, paths, turns, clips, times = zip(*rows, strict=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        np.savez_compressed(
            staged,
            features=features,
            paths=np.asarray(paths, np.float32),
            turns=turns,
            clips=clips,
            times=times,
        )
        staged.replace(path)
    print(f"Saved {len(rows)} historical trajectories.", flush=True)


class TrajectoryModel:
    """Select one historical shape at each cutoff. The current match is never a donor."""

    def __init__(self, path, exclude_match):
        with np.load(path, allow_pickle=False) as z:
            keep = np.char.partition(z["clips"], "_")[:, 0] != exclude_match
            if not np.any(keep):
                raise ValueError(
                    "The trajectory library needs tracks from a different training match."
                )
            self.tree = cKDTree(z["features"][keep])
            self.paths = z["paths"][keep]
            self.turns = z["turns"][keep]
            self.clips = z["clips"][keep]
            self.times = z["times"][keep]
        self.previous = None

    def reset(self):
        self.previous = None

    def predict(self, now, samples, current_ball, velocity, *, waypoint_xy=None):
        rows = np.asarray(samples, dtype=float).reshape(-1, 3)
        rows = rows[rows[:, 0] <= now]
        invalid = np.flatnonzero(~np.isfinite(rows).all(axis=1))
        if len(invalid):
            rows = rows[invalid[-1] + 1 :]
        gaps = np.flatnonzero(np.diff(rows[:, 0]) > MAX_GAP)
        if len(gaps):
            rows = rows[gaps[-1] + 1 :]
        ball = np.asarray(current_ball)
        feature = _prefix_feature(rows[:, 0], rows[:, 1:], now, ball, velocity)
        if feature is None:
            self.reset()
            return None
        distances, indices = self.tree.query(feature, k=min(32, self.tree.n))
        indices, distances = np.atleast_1d(indices), np.atleast_1d(distances)
        paths = ball + self.paths[indices]
        if waypoint_xy is not None:
            # A trained near-term estimate helps rank complete tracks. Moving one knot
            # to force an exact fit would introduce a kink in the chosen ball flight.
            distances += 0.6 * np.linalg.norm(paths[:, 4] - waypoint_xy, axis=1)
        # Keep real shapes within the image, without flattening a curve against the border.
        distances[np.any((paths < 0) | (paths > 1), axis=(1, 2))] = np.inf
        previous = self.previous
        if previous is not None and 0 < (dt := now - previous.cutoff_s) < 0.2:
            # Among close matches, prefer agreement at the same future instants. A changed
            # observed heading can still outweigh this small penalty after a reversal.
            leads = LEADS[[6, 16, 28]] + dt
            old = np.column_stack([np.interp(leads, LEADS, col) for col in previous.xy.T])
            distances += 0.18 * np.linalg.norm(paths[:, [6, 16, 28]] - old, axis=2).mean(axis=1)
        j = int(distances.argmin())
        if not np.isfinite(distances[j]):
            self.reset()
            return None
        i = indices[j]
        self.previous = BallTrajectory(
            float(now),
            LEADS,
            paths[j],
            int(self.turns[i]),
            str(self.clips[i]),
            float(self.times[i]),
        )
        return self.previous


def load_trajectories(clip_id, release=None):
    release = release or RacketVisionRelease.open()
    # The dataset revision pins the labels and splits. Include the extraction code and
    # scene-cut results because both affect which examples are safe to retrieve.
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(release.revision.encode())
    for match, rally in release.groups["train"]:
        video = release.root / "videos" / f"{match}_{rally}.mp4"
        record = release.probes.get(rel(video), {})
        digest.update(
            repr((match, rally, record.get("sha256"), record.get("scene_cuts_s"))).encode()
        )
    path = outputs_root() / "match_view" / "cache" / f"trajectories_{digest.hexdigest()[:16]}.npz"
    if not path.exists():
        _build_library(release, path)
    return TrajectoryModel(path, clip_id.rpartition("_")[0])
