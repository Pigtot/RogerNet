# Sample player and ball observations on the movie clock without reaching across a cut or into the future.
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rogernet.acquisition.inventory import sha256_file
from rogernet.data.dense_openings import OUT as DENSE
from rogernet.data.dense_openings import ROOT, load_movie, truths

OUT = ROOT / "outputs/player-ball-context"
STEPS = 15
# First six channels are recent ball motion. The next 14 record the original native outputs.
BALL_CHANNELS = 20
SIDES = ("near", "far")


def bounds_at(times, q):
    ix = np.searchsorted(times, q, side="right") - 1
    if not len(times):
        return np.zeros_like(q, dtype=float)
    return np.where(ix >= 0, times[np.maximum(ix, 0)], 0.0)


def observed(times, xy, q, start, age):
    # A measurement on a later frame, even one microsecond later, stays invisible.
    ix = np.searchsorted(times, q, side="right") - 1
    z = np.zeros((*q.shape, xy.shape[-1]), float)
    if not len(times):
        return z, np.zeros(q.shape, bool), np.zeros(q.shape, float)
    j = np.maximum(ix, 0)
    gap = q - times[j]
    ok = (ix >= 0) & (gap <= age) & (times[j] >= start) & np.isfinite(xy[j]).all(axis=-1)
    z[ok] = xy[j[ok]]
    return z, ok, np.where(ok, gap, 0)


def body(rows, side):
    fields = []
    for r in rows:
        foot = r.get(side)
        v = (r.get(side + "Pose") or {}).get("joints", [])
        joints = dict(zip(v[::2], v[1::2], strict=True)) if isinstance(v, list) else v
        line = []
        for p in (foot, joints.get("leftWrist"), joints.get("rightWrist")):
            line.extend((p["x"], p["y"]) if p else (np.nan, np.nan))
        fields.append(line)
    return np.array(fields, float).reshape(-1, 6)


def features(movie, replay):
    issues = replay["issues"]
    ticks = np.array([i["tick"] for i in issues], dtype=np.int64)
    if len(ticks) > 1 and np.diff(ticks).min() <= 0:
        raise ValueError("Unordered issues")
    native = np.array([i["xy"] for i in issues], float).reshape(-1, 7, 2)
    if not np.isfinite(native).all():
        raise ValueError("Bad native position")
    t = ticks / 12
    # The last grid time is exactly the issue, including noninteger frame rates.
    q = t[:, None] - np.arange(STEPS - 1, -1, -1)[None, :] * 0.2
    shot = bounds_at(movie.cuts, t)[:, None]
    start = np.maximum(shot, bounds_at(movie.starts, t)[:, None])
    b, bok, age = observed(movie.times, movie.xy, q, start, 0.21)
    bp, bpok, _ = observed(movie.times, movie.xy, q - 0.12, start, 0.12)

    def val(x, good):
        return np.where(good[..., None], x, 0)

    def channel(x):
        return x[..., None]

    ball = [
        val(2 * b - 1, bok),
        channel(bok),
        channel(age * 4),
        val(np.clip((b - bp) / 0.12, -4, 4), bok & bpok),
    ]
    # These are seven positions issued NOW by the current app. They never contain the true future.
    anchor = np.broadcast_to((2 * native.reshape(len(t), 14)[:, None, :] - 1), (len(t), STEPS, 14))
    data = [*ball, anchor]
    assert sum(x.shape[-1] for x in data) == BALL_CHANNELS
    poses = replay["players"]
    pt = np.array([r["t"] for r in poses], float)
    if len(pt) > 1 and np.diff(pt).min() <= 0:
        raise ValueError("Unordered player samples")
    pc = np.asarray(replay["playerCuts"])
    if len(pc) > 1 and np.diff(pc).min() < 0:
        raise ValueError("Unordered cuts")
    pstart = np.maximum(shot, bounds_at(pc, t)[:, None])
    side_masks = []
    for side in SIDES:
        joints = body(poses, side)
        feet, ok, p_age = observed(pt, joints[:, :2], q, pstart, 0.32)
        prev, pok, _ = observed(pt, joints[:, :2], q - 0.4, pstart, 0.26)
        v = val(np.clip((feet - prev) / 0.4, -2, 2), ok & pok)
        data += [
            val(2 * feet - 1, ok),
            channel(ok),
            channel(p_age * 3),
            v,
            val(3 * (b - feet), ok & bok),
        ]
        side_masks.append(ok[:, -1])
        for offset in (2, 4):
            wrist, wok, _ = observed(pt, joints[:, offset : offset + 2], q, pstart, 0.32)
            data += [
                val(4 * (wrist - feet), wok & ok),
                val(2 * (wrist - b), wok & bok),
                channel(wok),
            ]
    seq = np.concatenate(data, axis=-1).astype(np.float32)
    return ticks, seq, native[:, 4].astype(np.float32), np.stack(side_masks, axis=1)


def prepare(part, stem, meta, inv, probes):
    source = OUT / "replay" / (stem + ".json")
    is_atp = part == "atp"
    raw = (ROOT / "outputs/pan-tracking/raw" if is_atp else DENSE / "scans") / (
        stem + ".detections.json"
    )
    rp = json.loads(source.read_text())
    if sha256_file(raw) != rp["rawSHA256"] or rp["probeSHA256"] != meta["probe_sha256"]:
        raise ValueError("Mismatched native input")
    m = load_movie(stem, raw, inv, probes, library=is_atp)
    if rp["movieSHA256"] != json.loads(raw.read_text())["movieSHA256"]:
        raise ValueError("Wrong player movie")
    ticks, seq, base, sides = features(m, rp)
    y = np.array([truths(m, k / 12)[2] for k in ticks], np.float32).reshape(-1, 2)
    guard = np.maximum(bounds_at(m.cuts, ticks / 12), bounds_at(m.starts, ticks / 12))
    dest = OUT / "features" / (stem + ".npz")
    dest.parent.mkdir(exist_ok=True)
    with dest.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(
            f,
            tick=ticks,
            x=seq,
            old=base,
            y=y,
            sides=sides,
            track=guard,
            group=m.group,
            replay_sha=sha256_file(source),
            features_sha=sha256_file(Path(__file__)),
        )
    dest.with_suffix(".tmp").replace(dest)


def cache(parts):
    inv = json.loads((ROOT / "data/inventory/inventory.json").read_text())
    probes = json.loads((ROOT / "data/inventory/probes.json").read_text())
    meta = json.loads((OUT / "sources.json").read_text())
    h = sha256_file(Path(__file__))
    ready = 0
    for part in parts:
        for stem in meta["parts"][part]:
            replay = OUT / "replay" / (stem + ".json")
            if not replay.is_file():
                continue
            dest = OUT / "features" / (stem + ".npz")
            if dest.is_file():
                with np.load(dest) as saved:
                    if str(saved["features_sha"]) == h and str(saved["replay_sha"]) == sha256_file(
                        replay
                    ):
                        ready += 1
                        continue
            prepare(part, stem, meta, inv, probes)
            ready += 1
    return ready
