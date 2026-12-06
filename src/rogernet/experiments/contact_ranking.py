# Learn a correction to the installed flight, then choose a court-projected trajectory.
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import pickle
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from rogernet.config import project_root
from rogernet.data.ace_contacts import SCALE, load_release, target
from rogernet.experiments.ace_first_contact import issues, paired, passes, score, write

ROOT = project_root()
SPEC = ROOT / "docs/benchmarks/contact-ranking-protocol.json"
OUT = ROOT / "outputs/flight-ranking"
UNITS = np.array([1280.0, 720.0, 450.0])


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def replay(seqs, phase, out, exe, res, turns=False):
    inputs = []
    for s in seqs:
        ticks = list(range(0, len(s.xy), 2)) if phase == "train" else issues(s)
        marks = [
            {"t": i / 30, "x": x / 1280, "y": y / 720} if np.isfinite(x + y) else {"t": i / 30}
            for i, (x, y) in enumerate(s.xy)
        ]
        inputs.append({"key": s.key, "court": s.court, "marks": marks, "ticks": ticks})
    ip = out / (phase + "-inputs.json")
    op = out / (phase + "-paths.json")
    write(ip, inputs)
    # A cache is valid only for this executable, input and both installed models.
    res_hash = hashlib.sha256()
    for name in ("LongForecast.mlmodelc", "HalfSecondForecast.mlmodelc"):
        for f in sorted((res / name).rglob("*")):
            if f.is_file():
                res_hash.update(f.relative_to(res).as_posix().encode() + bytes.fromhex(digest(f)))
    manifest = out / (phase + "-source.json")
    identity = {
        "turns": turns,
        "input": digest(ip),
        "exe": digest(exe),
        "models": res_hash.hexdigest(),
    }
    if (
        not manifest.exists()
        or not op.exists()
        or json.loads(manifest.read_text()) != identity | {"output": digest(op)}
    ):
        subprocess.run(
            [str(exe), str(res), str(ip), str(op), *(["--turns"] if turns else [])], check=True
        )
        write(manifest, identity | {"output": digest(op)})
    data = json.loads(op.read_text())
    return {
        (r["key"], r["tick"]): (np.array(r["base"]), np.array(r["paths"]).reshape(-1, 9))
        for r in data
    }


def raw_feature_grid(marks, t):
    # The ACE learner was trained at 30 Hz. One observation can occupy one grid cell.
    # Empty cells stay empty and every source sample must have arrived by the issue time.
    stamps = [r["t"] for r in marks]
    xy = np.full((30, 2), np.nan)
    for i in range(30):
        clock = t - (29 - i) / 30
        j = bisect.bisect_right(stamps, min(t, clock + 1e-10)) - 1
        if j < 0 or stamps[j] <= clock - 1 / 30 + 1e-10:
            continue
        m = marks[j]
        if m.get("x") is not None and m.get("y") is not None:
            xy[i] = [m["x"] * 1280, m["y"] * 720]
    return xy


def feature(s, i, base, paths):
    """No sequence length, future marks, shot labels, game ID or scoring lead is encoded."""
    if not 0 <= i < len(s.xy):
        return None
    xy = s.xy[max(0, i - 29) : i + 1] / SCALE
    valid = np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1])
    idx = np.flatnonzero(valid)
    if not len(idx):
        return None
    last = xy[idx[-1]]
    features = [*last, *base[:3], *((base[:2] - last) * 4), len(xy) - idx[-1] - 1]
    points = np.array([[p["x"], p["y"]] for p in s.court["corners"]])
    features.extend(points.ravel())
    # Recent velocity and acceleration distinguish a far-side strike from a ball
    # approaching the viewer. Aggregate at fixed physical lags, including gaps.
    for lo, hi in [(0, 3), (0, 7), (3, 9), (7, 14), (0, 14), (12, 22), (19, 29)]:
        keep = idx[(idx >= len(xy) - 1 - hi) & (idx <= len(xy) - 1 - lo)]
        if len(keep) >= 2:
            t = (keep - keep.mean()) / 30
            centered = xy[keep] - xy[keep].mean(0)
            v = t @ centered / (t @ t)
            residual = np.sqrt(np.mean((centered - t[:, None] * v) ** 2, axis=0)) * 20
            features.extend([len(keep) / 10, *v, *residual])
        else:
            features.extend([0, 0, 0, 0, 0])
    features.append(len(paths) / 25)
    for lead in (0.15, 0.35, 0.55, 0.8):
        if len(paths):
            p = paths[np.argmin(abs(paths[:, 2] - lead))]
            features.extend([*((p[:2] - last) * 4), p[2], p[3] / 10, p[4] / 3, p[5] / 10])
        else:
            features.extend([0] * 6)
    return features


def fit(seqs, raw):
    x, y, group = [], [], []
    for s in seqs:
        for i in range(0, len(s.xy), 2):
            record = raw.get((s.key, i))
            t = target(s, i)
            if record is None or t is None or t is False:
                continue
            base, paths = record
            if not (0 < base[2] <= 1):
                continue
            pos, frames = t
            x.append(feature(s, i, base, paths))
            y.append((np.r_[pos / SCALE, frames / 30] - base[:3]) * UNITS)
            group.append(s.game)
    counts = Counter(group)
    weights = [len(group) / (len(counts) * counts[g]) for g in group]
    net = ExtraTreesRegressor(
        n_estimators=192, min_samples_leaf=8, max_features=0.8, n_jobs=4, random_state=37
    )
    net.fit(x, y, sample_weight=weights)
    return net, {"usable_windows": len(x), "windows_by_game": dict(counts), "features": len(x[0])}


def choose(base, paths, correction, weight):
    # An uncalibrated endpoint cannot be painted as a physical flight. Choose a
    # complete native hypothesis, or the same installed flight when the set is empty.
    if not len(paths) or not 0 < base[2] <= 1:
        return base[:3], -1
    goal = base[:3] * UNITS + weight * correction
    d0 = np.sum((base[:3] * UNITS - goal) ** 2)
    cost = np.sum((paths[:, :3] * UNITS - goal) ** 2, axis=1) + (2 * paths[:, 3]) ** 2
    j = int(np.argmin(cost))
    return (paths[j, :3], j) if cost[j] < d0 else (base[:3], -1)


def distributions(seqs, raw, net, weight):
    items = [(s, i, raw[s.key, i]) for s in seqs for i in issues(s) if (s.key, i) in raw]
    delta = net.predict([feature(s, i, b, p) for s, i, (b, p) in items])
    native, candidate = {}, {}
    moves = 0
    for (s, i, (b, p)), d in zip(items, delta, strict=True):
        q, j = choose(b, p, d, weight)
        native[s.key, i] = b[:3] * [1280, 720, 1]
        candidate[s.key, i] = q * [1280, 720, 1]
        moves += int(j >= 0)
    return native, candidate, moves


def diagnose(seqs, raw):
    facts = {}
    for w in (12, 6):
        n = joint = 0
        errs, along, across, match_error, at_true_time = [], [], [], [], []
        for s in seqs:
            for h in s.first_contacts:
                i = int(h) - w
                if (s.key, i) not in raw or not np.isfinite(s.xy[h]).all():
                    continue
                base, paths = raw[s.key, i]
                choices = np.vstack((base[:3], paths[:, :3]))
                ep = choices[:, :2] * SCALE
                distance = np.linalg.norm(ep - s.xy[h], axis=1)
                close = abs(choices[:, 2] - w / 30) <= 2 / 30 + 1e-7
                joint += int(np.any(close & (distance <= 15)))
                errs.append(float(distance.min()))
                if close.any():
                    at_true_time.append(float(distance[close].min()))
                history = s.xy[max(0, i - 4) : i + 1]
                history = history[np.isfinite(history).all(1)]
                if len(history) >= 2:
                    direction = history[-1] - history[0]
                    mag = np.linalg.norm(direction)
                    if mag > 2:
                        direction /= mag
                        e = ep[0] - s.xy[h]
                        along.append(abs(e @ direction))
                        across.append(abs(e @ [-direction[1], direction[0]]))
                match_error.append(float(distance[0]))
                n += 1
        facts[str(w)] = {
            "native_issued": n,
            "native_mean_px": float(np.mean(match_error)),
            "retrospective_joint_ceiling": joint,
            "retrospective_best_location_mean_px": float(np.mean(errs)),
            "mean_best_location_with_time_within_2_frames_px": float(np.mean(at_true_time))
            if at_true_time
            else None,
            "with_time_choice": len(at_true_time),
            "direction_count": len(along),
            "native_abs_along_motion_px": float(np.mean(along)),
            "native_abs_cross_motion_px": float(np.mean(across)),
        }
    return facts


def assess(seqs, raw, net, w):
    native, new, moved = distributions(seqs, raw, net, w)
    a, r = score(seqs, native)
    b, s = score(seqs, new)
    pp = paired(r, s)
    strict = (
        passes(a, b, pp)
        and pp["candidate_ms"] < pp["native_ms"]
        and b["warnings"]["6"]["mean_location_px"] <= a["warnings"]["6"]["mean_location_px"]
        and b["warnings"]["6"]["joint_hits"] >= a["warnings"]["6"]["joint_hits"]
    )
    return {
        "weight": w,
        "native": a,
        "candidate": b,
        "paired": pp,
        "accepted": bool(strict),
        "changed_issue_ticks": moved,
    }, s


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path, default=ROOT / "build/flight-ranking/replay")
    p.add_argument(
        "--resources",
        type=Path,
        default=Path.home() / "Applications/RogerNet.app/Contents/Resources",
    )
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument(
        "--turns", action="store_true", help="Use the preregistered velocity-change study."
    )
    a = p.parse_args()
    if a.turns and a.out == OUT:
        a.out = ROOT / "outputs/flight-turn"
    a.out.mkdir(exist_ok=True, parents=True)
    seqs, audit = load_release()
    spec = json.loads(SPEC.read_text())
    data = {
        k: [s for s in seqs if s.game in spec[k + "_games"]]
        for k in ("training", "validation", "test")
    }
    train = replay(data["training"], "train", a.out, a.replay, a.resources, a.turns)
    net, fit_info = fit(data["training"], train)
    model = a.out / "research-ensemble.pkl"
    model.write_bytes(pickle.dumps(net))
    report = {
        "source": audit,
        "protocol_sha256": digest(SPEC),
        "candidate_sha256": digest(model),
        "fit": fit_info,
    }
    if a.turns:
        report["turn_protocol_sha256"] = digest(ROOT / "docs/benchmarks/contact-turn-protocol.json")
    val = replay(data["validation"], "validation", a.out, a.replay, a.resources, a.turns)
    opts = []
    for weight in (0.35, 0.70, 1.0):
        obj, rows = assess(data["validation"], val, net, weight)
        write(a.out / f"val-{weight}-events.json", rows)
        opts.append(obj)
    report["validation"] = opts
    report["validation_diagnostics"] = diagnose(data["validation"], val)
    allowed = [r for r in opts if r["accepted"]]
    report["test_candidate_scored"] = bool(allowed)
    if allowed:
        win = min(
            allowed,
            key=lambda o: (
                -o["candidate"]["warnings"]["12"]["joint_hits"],
                o["candidate"]["warnings"]["12"]["mean_location_px"],
            ),
        )
        test = replay(data["test"], "test", a.out, a.replay, a.resources, a.turns)
        report["test"], rows = assess(data["test"], test, net, win["weight"])
        write(a.out / "test-events.json", rows)
    write(a.out / "results.json", report)
    print(
        json.dumps(
            {
                "fit": fit_info,
                "val": [
                    (r["weight"], r["paired"], r["candidate"]["warnings"], r["accepted"])
                    for r in opts
                ],
                "test": report.get("test"),
                "diagnostics": report["validation_diagnostics"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
