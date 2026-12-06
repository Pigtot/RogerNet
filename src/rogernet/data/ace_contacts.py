# Reassemble broadcast frame coordinates independently of the publisher's shot boundaries.
from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from rogernet.acquisition.inventory import load, rel, sha256_file
from rogernet.config import project_root

REVISION = "c8a06264b2583d5c145decbb930d471450492388"
SCALE = np.array([1280.0, 720.0])
WINDOW = 24
HORIZON = 30


@dataclass
class Sequence:
    game: int
    key: str
    first: int
    xy: np.ndarray
    court: dict | None
    contacts: np.ndarray
    first_contacts: np.ndarray
    covered: np.ndarray


def corners(k, m):
    if k.shape != (3, 4) or m.shape != (4, 4):
        raise ValueError("Unknown camera format")
    xyz = np.array([[l, w, 0, 1] for l in (-6.4, 6.4) for w in (-4.115, 4.115)])
    uvz = xyz @ (k @ m).T
    if np.any(uvz[:, 2] <= 0) or not np.all(np.isfinite(uvz)):
        return None
    uv = uvz[:, :2] / uvz[:, 2:] / SCALE
    if np.any((uv < 0) | (uv > 1)):
        return None
    return {"corners": [{"x": x, "y": y} for x, y in uv], "serviceLines": True}


def load_release(root=None):
    root = root or project_root() / "data/raw/ace-bounce-coordinates"
    inv = load()
    count = Counter()
    clips = defaultdict(list)
    files = sorted(root.glob("data/trajectory_*"))
    if len(files) != 517:
        raise ValueError("Incomplete ACE release")
    for path in [
        root / "README.md",
        *(
            p / n
            for p in files
            for n in (
                "info.json",
                "times.npy",
                "r_img.npy",
                "hits.npy",
                "start_serve.npy",
                "Mint.npy",
                "Mext.npy",
            )
        ),
    ]:
        rec = inv[rel(path)]
        if (
            rec["revision"] != REVISION
            or rec["sha256"] != sha256_file(path)
            or rec["source_id"] != "ace-bounce-coordinates"
        ):
            raise ValueError(f"Unverified data file {path}")
        count["verified_files"] += 1
    for p in files:
        meta = json.loads((p / "info.json").read_text())

        def arr(name, p=p):
            return np.load(p / (name + ".npy"), allow_pickle=False)

        t, pos, hit = arr("times"), arr("r_img"), arr("hits").reshape(-1)
        start, end = int(meta["start"]), int(meta["end"])
        if (
            len(t) != end - start
            or pos.shape != (len(t), 3)
            or not np.allclose(t, np.arange(len(t)) / 30)
        ):
            raise ValueError(f"Unexpected original frame convention: {p.name}")
        if not np.isin(pos[:, 2], [0, 1]).all():
            raise ValueError(f"Unknown visibility code: {p.name}")
        # The source card describes a Boolean visibility and exports a third channel.
        visible = (
            (pos[:, 2] != 0)
            & np.isfinite(pos[:, :2]).all(1)
            & ((pos[:, :2] >= 0) & (pos[:, :2] <= SCALE)).all(1)
        )
        xy = np.where(visible[:, None], pos[:, :2], np.nan)
        raw = np.rint(hit * 30).astype(int)
        if not np.allclose(hit, raw / 30) or len(raw) and ((raw < 0) | (raw >= len(t))).any():
            raise ValueError(f"Contact is not a source frame: {p.name} {hit}")
        hitframes = sorted(set((start + raw).tolist()))
        k, m = arr("Mint"), arr("Mext")
        # No numeric frame is removed because a camera cannot be projected.
        court = corners(k, m)
        camera = np.round(k @ m, 7).tobytes()
        count["shot_segments"] += 1
        count["segments_without_bounce"] += not len(hitframes)
        count["published_contacts_before_deduplication"] += len(raw)
        count["published_nonzero_serve_frame"] += bool(arr("start_serve").item())
        clips[int(meta["game"]), int(meta["clip"])].append((start, xy, camera, court, hitframes))
    runs = []
    for (game, clip), shots in sorted(clips.items()):
        frames, cameras, layouts, hits, firsts = {}, {}, {}, set(), set()
        conflict = set()
        for start, xy, camera, court, hitframes in sorted(shots, key=lambda s: s[0]):
            hits.update(hitframes)
            firsts.update(hitframes[:1])
            for i, row in enumerate(xy, start):
                if i in cameras and cameras[i] != camera:
                    raise ValueError("Disagreeing cameras on same original frame")
                cameras[i], layouts[i] = camera, court
                if i not in frames or not np.isfinite(frames[i]).all():
                    frames[i] = row
                elif np.isfinite(row).all() and not np.array_equal(row, frames[i]):
                    conflict.add(i)
        for i in conflict:
            frames[i] = np.full(2, np.nan)
        count["conflicting_frames"] += len(conflict)
        ticks = np.array(sorted(frames))
        breaks = [
            i
            for i in range(1, len(ticks))
            if ticks[i] - ticks[i - 1] > 4 or cameras[ticks[i]] != cameras[ticks[i - 1]]
        ]
        for ticks1 in np.split(ticks, breaks):
            a, b = int(ticks1[0]), int(ticks1[-1])

            def within(group, a=a, b=b):
                return np.array(sorted(h - a for h in group if a <= h <= b), dtype=int)

            runs.append(
                Sequence(
                    game,
                    f"{game}/{clip}/{a}",
                    a,
                    np.stack([frames.get(i, [np.nan, np.nan]) for i in range(a, b + 1)]),
                    layouts[a],
                    within(hits),
                    within(firsts),
                    np.array([i in frames for i in range(a, b + 1)]),
                )
            )
    count.update(
        games=len({r.game for r in runs}),
        clips=len(clips),
        continuous_sequences=len(runs),
        timeline_frames=sum(len(r.xy) for r in runs),
        source_frames=sum(int(r.covered.sum()) for r in runs),
        visible_frames=sum(int(np.isfinite(r.xy[:, 0]).sum()) for r in runs),
    )
    return runs, dict(count)


def prefix(xy, i):
    """Only rows ending at i are accessible. Pad absence and never invent a ball observation."""
    if not 0 <= i < len(xy):
        return None
    recent = xy[max(0, i - WINDOW + 1) : i + 1] / SCALE
    rows = np.zeros((WINDOW, 8), dtype=np.float32)
    good = np.isfinite(recent).all(1)
    indices = np.flatnonzero(good)
    if len(indices) < 3 or len(recent) - 1 - indices[-1] > 3:
        return None
    anchor = recent[indices[-1]]
    j = WINDOW - len(recent) + indices
    rows[j, :2] = (recent[indices] - 0.5) * 2
    rows[j, 2:4] = (recent[indices] - anchor) * 5
    rows[j, 4] = 1
    if len(indices) > 1:
        dt = np.diff(indices)
        rows[j[1:], 5:7] = np.clip(np.diff(recent[indices], axis=0) / dt[:, None] * 30, -3, 3)
        rows[j[1:], 7] = np.minimum(dt, 10) / 10
    return rows, anchor


def target(s, i):
    """Return an endpoint label, a known negative, or None for a censored future."""
    k = np.searchsorted(s.contacts, i, side="right")
    if k < len(s.contacts) and s.contacts[k] - i <= HORIZON:
        tick = s.contacts[k]
        if not np.isfinite(s.xy[tick]).all():
            return None
        return (s.xy[tick], int(tick - i))
    return False if i + HORIZON < len(s.xy) and s.covered[i + 1 : i + 1 + HORIZON].all() else None
