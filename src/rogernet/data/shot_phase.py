# Align observed ball motion to a detected strike and keep future scoring labels outside the feature builder.
import json
from pathlib import Path

import numpy as np

from rogernet.acquisition.inventory import sha256_file
from rogernet.data.dense_openings import ROOT, load_movie, truths
from rogernet.evaluation.ball_tracking import HELD_OUT
from rogernet.experiments import racket_hits as rh

OUT = ROOT / "outputs/shot-phase"
STEPS = 16
BALL_CHANNELS = 20
PHASE_CHANNELS = 24
DIAG = np.array([16.0, 9.0]) / np.hypot(16, 9)


def samples(times, xy, query, start, cutoff):
    q = np.asarray(query, dtype=float)
    ix = np.searchsorted(times, q, side="right") - 1
    z = np.zeros(q.shape + (2,), float)
    if not len(times):
        return z, np.zeros(q.shape, bool), np.zeros(q.shape)
    j = np.maximum(ix, 0)
    age = q - times[j]
    ok = (
        (ix >= 0)
        & (q <= cutoff)
        & (times[j] >= start)
        & (age >= 0)
        & (age <= 0.15)
        & np.isfinite(xy[j]).all(-1)
    )
    z[ok] = xy[j[ok]]
    return z, ok, np.where(ok, age, 0)


def feature(times, xy, events, row):
    cutoff = row["t"] / 30
    start = row["start"]
    previous = [e for e in events if e["start"] == start and e["available"] <= row["t"]]
    if not previous or previous[-1]["contact"] != row["contact"]:
        raise ValueError("Issue used an unavailable strike")
    hit = previous[-1]["contact"] / 30
    q = cutoff + np.linspace(-1.5, 0, STEPS)
    pts, seen, age = samples(times, xy, q, start, cutoff)
    lag, ok, dt = samples(times, xy, q - 0.10, start, cutoff)
    delta = np.maximum(0.02, 0.10 - age + dt)
    velocity = np.where((ok & seen)[:, None], np.clip((pts - lag) / delta[:, None], -4, 4), 0)
    native = np.asarray(row["xy"])
    ball = np.column_stack(
        [pts, seen, age / 0.15, velocity, np.tile(native.reshape(-1), (STEPS, 1))]
    )
    # The inferred strike is in the past at issuance. Its time can align the whole observed prefix.
    marks, valid, _ = samples(times, xy, hit + np.array([-0.15, 0, 0.12, 0.25]), start, cutoff)
    landmarks = np.column_stack([marks, valid]).ravel()
    gaps = np.zeros(3)
    historical = np.diff([e["contact"] / 30 for e in previous])
    if len(historical):
        gaps[: min(3, len(historical))] = historical[::-1][:3]
    good = gaps[(gaps >= 0.35) & (gaps <= 3)]
    if len(good):
        period = np.median(good) * 2
        cycle = (cutoff + 3 - hit) * 2 * np.pi / period
        periodic = [np.sin(cycle), np.cos(cycle), 1.0]
    else:
        periodic = [0.0, 0.0, 0.0]
    phase = np.column_stack(
        [
            np.clip(q - hit, -2, 2),
            q >= hit,
            np.tile(np.r_[cutoff - hit, landmarks, gaps, np.array(gaps) > 0, periodic], (STEPS, 1)),
        ]
    )
    return np.concatenate([ball, phase], axis=1).astype(np.float32)


def prepare(parts):
    jobs = json.loads((OUT / "jobs.json").read_text())
    labels = rh.load()
    inv = json.loads((ROOT / "data/inventory/inventory.json").read_text())
    probes = json.loads((ROOT / "data/inventory/probes.json").read_text())
    for part in parts:
        rows = []
        for job in jobs:
            if job["part"] != part:
                continue
            src, name = job["source"], job["name"]
            native = json.loads(Path(job["dest"]).read_text())
            assert native["sha"] == job["sha"] == sha256_file(Path(job["raw"]))
            if not native["issues"]:
                continue
            raw = json.loads(Path(job["raw"]).read_text())
            obs = raw["observations"]
            times = np.array([r["t"] for r in obs], float)
            xy = np.array([[r.get("x", np.nan), r.get("y", np.nan)] for r in obs], float).reshape(
                -1, 2
            )
            assert (np.diff(times) > 0).all()
            if src in ("rv", "atp"):
                m = load_movie(name, Path(job["raw"]), inv, probes, library=src == "atp")
                group = m.group
                if src == "atp" and group not in HELD_OUT:
                    continue
            else:
                g, c = map(int, name.replace("game", "").replace("clip", "").split("-"))
                label_xy, ev = labels[g, c]
                ground = np.array(rh.events(ev, 1))
                group = "game" + str(g)
            seen = set()
            for r in native["issues"]:
                f = r["t"]
                t = f / 30
                first = r["contact"] not in seen
                seen.add(r["contact"])
                if src in ("rv", "atp"):
                    y = truths(m, t)[2]
                    future = -1
                else:
                    y = label_xy[f + 90] if f + 90 < len(label_xy) else [np.nan, np.nan]
                    future = int(np.sum((ground > f) & (ground <= f + 90)))
                z = feature(times, xy, native["strikes"], r)
                old = np.array(r["xy"][4])
                last = xy[
                    np.flatnonzero((times <= t) & (times >= r["start"]) & np.isfinite(xy).all(1))[
                        -1
                    ]
                ]
                rows.append((z, old, last, y, first, src, name, group, f, r["contact"], future))
        if not rows:
            raise ValueError("No issued cases for " + part)
        keys = [
            "x",
            "old",
            "last",
            "y",
            "first",
            "source",
            "name",
            "group",
            "tick",
            "contact",
            "future",
        ]
        data = {k: np.asarray(v) for k, v in zip(keys, zip(*rows, strict=True), strict=True)}
        np.savez_compressed(OUT / (part + ".npz"), **data)
        print(
            part,
            len(rows),
            data["x"].shape,
            [
                (
                    s,
                    int(
                        np.sum(
                            (data["source"] == s) & data["first"] & np.isfinite(data["y"]).all(1)
                        )
                    ),
                )
                for s in np.unique(data["source"])
            ],
            flush=True,
        )
