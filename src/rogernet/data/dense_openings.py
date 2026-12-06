# Pair causal native detector histories with direct ball labels kept outside model inputs.
from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

import numpy as np

from rogernet.acquisition.inventory import sha256_file
from rogernet.config import project_root
from rogernet.data.racketvision import _manual_ball
from rogernet.evaluation.ball_tracking import HELD_OUT
from rogernet.video.probe import frame_times

ROOT = project_root()
OUT = ROOT / "outputs/dense-openings"
LEADS = np.array([0.2, 0.5, 3.0])
SIZE = np.array([1920.0, 1080.0])
TOL = 0.035
STEPS = 12


@dataclass
class Movie:
    name: str
    group: str
    times: np.ndarray
    xy: np.ndarray
    starts: np.ndarray
    cuts: np.ndarray
    label_cuts: np.ndarray
    labels_t: np.ndarray
    labels_xy: np.ndarray
    duration: float


def load_movie(stem, rawpath, inv, probes, *, library=False):
    r = json.loads(rawpath.read_text())
    if [r["width"], r["height"]] != SIZE.tolist() or r["chunkSeconds"] != 5:
        raise ValueError("Unexpected scanner schema")
    if library:
        video = ROOT / "outputs/Match Library" / (stem + ".mp4")
        labels = json.loads(video.with_suffix(".roger.json").read_text())
        if (
            labels["videoSHA256"] != r["movieSHA256"]
            or "review" not in labels["observationSource"].lower()
        ):
            raise ValueError(f"Need paired human ball marks for {stem}")
        gt = np.array(
            [[m["t"], m.get("x", np.nan), m.get("y", np.nan)] for m in labels["observations"]],
            float,
        )
        group = parse_qs(urlparse(labels["sourceURL"]).query).get("v", [stem.split("-p")[0]])[0]
        label_cuts = labels["cuts"]
    else:
        group, clip = stem.rsplit("_", 1)
        base = ROOT / "data/raw/racketvision/tennis"
        video = base / "videos" / (stem + ".mp4")
        path = base / "all" / group / "csv" / (clip + "_ball.csv")
        rec = inv[str(path.relative_to(ROOT))]
        vrec = inv[str(video.relative_to(ROOT))]
        if (
            rec["revision"] != vrec["revision"]
            or sha256_file(path) != rec["sha256"]
            or r["movieSHA256"] != vrec["sha256"]
        ):
            raise ValueError(f"Unverified movie/marks for {stem}")
        probe = probes[str(video.relative_to(ROOT))]
        if probe["sha256"] != r["movieSHA256"] or not probe["decode_ok"]:
            raise ValueError("Stale video audit")
        pts = frame_times(video)
        frame, positions = _manual_ball(path, len(pts), (1080, 1920))
        gt = np.column_stack((pts[frame], positions / SIZE))
        label_cuts = probe["scene_cuts_s"]
    if sha256_file(video) != r["movieSHA256"]:
        raise ValueError("Movie changed")
    if len(gt) and np.any(np.diff(gt[:, 0]) <= 0):
        raise ValueError(f"Unsorted reference for {stem}")
    obs = r["observations"]
    times = np.array([m["t"] for m in obs], float)
    xy = np.array([[m.get("x", np.nan), m.get("y", np.nan)] for m in obs], float).reshape(-1, 2)
    if len(times) and np.any(np.diff(times) <= 0):
        raise ValueError("Unsorted raw stream")
    bounds = set(r["trackStarts"])
    chunk = -1
    for t in times:
        if int(t / 5) != chunk:
            chunk = int(t / 5)
            bounds.add(t)
    return Movie(
        stem,
        group,
        times,
        xy,
        np.array(sorted(bounds)),
        np.asarray(r["cuts"]),
        np.unique([*r["cuts"], *label_cuts]),
        gt[:, 0],
        gt[:, 1:],
        r["duration"],
    )


def latest(bound, t):
    j = np.searchsorted(bound, t, side="right")
    return float(bound[j - 1]) if j else 0.0


def installed(times, xy, t, scene):
    # Mirror the Swift sampler. Verify this decision against production on real prefixes.
    chosen = []
    last = float("inf")
    for i in range(len(times) - 1, -1, -1):
        if times[i] < max(scene, t - 1 - 1e-5):
            break
        if last - times[i] >= 0.12 - 1e-6:
            chosen.append(i)
            last = times[i]
            if len(chosen) == 8:
                break
    spaced = len(chosen) >= 3 and t - times[chosen[0]] <= 0.1 if chosen else False
    seen = sum(np.isfinite(xy[i]).all() and ((xy[i] >= 0) & (xy[i] <= 1)).all() for i in chosen)
    full = spaced and seen >= 2 and t - scene >= 1 - 1e-5
    short = spaced and seen >= 3 and 0.27 - 1e-5 <= t - scene < 1 - 1e-5
    return np.array([full, full or short, full], bool)


def measured_prefix(times, xy, t):
    # Pass the issue clock separately: an old last mark is not the current ball.
    ok = (
        (times <= t)
        & (times > t - STEPS / 30 - 1e-9)
        & np.isfinite(xy).all(1)
        & ((xy >= 0) & (xy <= 1)).all(1)
    )
    times = times[ok]
    xy = xy[ok]
    if len(times) < 3 or t - times[-1] > 0.061:
        return None
    jumps = np.flatnonzero(np.diff(times) > 0.105)
    if len(jumps):
        times = times[jumps[-1] + 1 :]
        xy = xy[jumps[-1] + 1 :]
    if len(times) < 3 or times[-1] - times[0] < 0.065:
        return None
    seq = np.zeros((STEPS, 8), dtype=np.float32)
    anchor = xy[-1]
    # Slot indices tag elapsed time. Keep the latest actual camera measurement per slot.
    used = {}
    for i, stamp in enumerate(times):
        slot = STEPS - 1 - int(np.floor((t - stamp) * 30 + 1e-8))
        if 0 <= slot < STEPS:
            used[slot] = i
    if len(used) < 3:
        return None
    for j, i in used.items():
        seq[j] = [
            (xy[i, 0] - 0.5) * 2,
            (xy[i, 1] - 0.5) * 2,
            *((xy[i] - anchor) * 4),
            1.0,
            (times[i] - t) * 3,
            0,
            0,
        ]
        if i:
            seq[j, 6:] = np.clip((xy[i] - xy[i - 1]) / max(1e-8, times[i] - times[i - 1]), -4, 4)
    stats = []
    for horizon in [0.08, 0.16, 0.32]:
        mask = times >= times[-1] - horizon - 1e-8
        ts = times[mask]
        p = xy[mask]
        if len(ts) >= 2:
            dt = ts - ts.mean()
            v = dt @ (p - p.mean(0)) / max(float(dt @ dt), 1e-10)
            rms = np.mean(abs(p - p.mean(0) - dt[:, None] * v), axis=0)
            disp = p[-1] - p[0]
        else:
            v = rms = disp = np.zeros(2)
        stats += list(np.clip(v, -5, 5)) + list(rms * 20) + list(disp * 5) + [len(ts) / 20]
    velocity = np.array(stats[7:9])
    return (
        seq,
        np.array([*anchor, t - times[-1], times[-1] - times[0], *stats], np.float32),
        anchor,
        velocity,
    )


def truths(m, t):
    y = np.full((3, 2), np.nan)
    for j, h in enumerate(LEADS):
        goal = t + h
        if goal > m.duration + 1e-6:
            continue
        low = bisect.bisect_left(m.labels_t, goal - TOL)
        high = bisect.bisect_right(m.labels_t, goal + TOL)
        indices = [
            k
            for k in range(low, high)
            if np.isfinite(m.labels_xy[k]).all()
            and (m.labels_xy[k] >= 0).all()
            and (m.labels_xy[k] <= 1).all()
            and abs(m.labels_t[k] - goal) <= TOL
            and m.labels_t[k] > t
        ]
        if not indices:
            continue
        k = min(indices, key=lambda k: abs(m.labels_t[k] - goal))
        # A cut after issue but before the target is unknowable at issue. Censor its score only.
        if np.searchsorted(m.label_cuts, max(goal, m.labels_t[k]), side="right") != np.searchsorted(
            m.label_cuts, t, side="right"
        ):
            continue
        y[j] = m.labels_xy[k]
    return y


def windows(m, train=False):
    examples = []
    schedule = []
    for tick in range(math.ceil(m.duration * 12)):
        t = tick / 12
        scene = latest(m.cuts, t)
        start = max(scene, latest(m.starts, t))
        a, b = (
            np.searchsorted(m.times, max(start, t - 1 - 1e-5)),
            np.searchsorted(m.times, t, side="right"),
        )
        times = m.times[a:b]
        xy = m.xy[a:b]
        existing = installed(times, xy, t, scene)
        label = truths(m, t)
        available = np.isfinite(label[:, 0])
        normalized = t / m.duration
        record = (m.name, tick, m.group, normalized)
        actual = measured_prefix(times, xy, t)
        schedule.append([*record, *available, *existing, actual is not None])
        if actual is not None and (train or not existing.all()):
            examples.append((*actual, label.astype(np.float32), existing, record))
        # An artificial restart is used only during training. Neither the labels nor
        # future times determine its location; no state crosses a real cut/reacquisition.
        if train and tick % 2 == 0 and existing.all() and actual is not None:
            span = (0.09, 0.12, 0.16, 0.20, 0.24, 0.30)[
                (tick // 2 + int(m.name.split("_")[0].removeprefix("match"))) % 6
            ]
            first = np.searchsorted(times, t - span)
            short = measured_prefix(times[first:], xy[first:], t)
            if short is not None:
                examples.append((*short, label.astype(np.float32), np.zeros(3, bool), record))
    return examples, schedule


def collect(part, *, limit=None):
    inv = json.loads((ROOT / "data/inventory/inventory.json").read_text())
    probes = json.loads((ROOT / "data/inventory/probes.json").read_text())
    library = part in ("atp", "atp8")
    folder = ROOT / "outputs/pan-tracking/raw" if library else OUT / "scans"
    stems = (
        sorted(
            p.name.split(".detections")[0]
            for p in folder.glob("*.detections.json")
            if p.stem != "vina.detections"
        )
        if library
        else json.loads((OUT / "scan-source.json").read_text())["parts"][part]
    )
    data = []
    schedule = []
    for stem in stems[:limit]:
        m = load_movie(stem, folder / (stem + ".detections.json"), inv, probes, library=library)
        if part == "atp8" and m.group not in HELD_OUT:
            continue
        ds, sc = windows(m, train=part == "train")
        data.extend(ds)
        schedule.extend(sc)
    if not data:
        raise ValueError("No usable dense history")
    seq, aux, anchor, v, y, old, rec = zip(*data, strict=True)
    return {
        "seq": np.stack(seq),
        "aux": np.stack(aux),
        "a": np.stack(anchor),
        "v": np.stack(v),
        "y": np.stack(y),
        "old": np.stack(old),
        "rec": list(rec),
        "schedule": schedule,
    }
