# Identify a recent racket strike from past ball motion and count mistaken bounce triggers separately.
from __future__ import annotations

import argparse
import csv
import io
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from rogernet.acquisition import inventory
from rogernet.acquisition.tracknet_events import REV
from rogernet.acquisition.tracknet_events import ROOT as RAW
from rogernet.config import project_root

OUT = project_root() / "outputs/racket-hits"
SIZE = np.array([1280.0, 720.0])
SPLIT = {"train": {1, 3, 4, 5, 6, 7}, "val": {2, 8}, "test": {9, 10}}
THRESH = [
    0.15,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
    0.98,
]


def load():
    inv = inventory.load()
    clips = {}
    for f in sorted(RAW.glob("game*/*.csv")):
        rec = inv[inventory.rel(f)]
        assert rec["revision"] == REV and rec["sha256"] == inventory.sha256_file(f)
        rows = list(csv.reader(io.StringIO(f.read_text(encoding="utf-8-sig"))))[1:]
        parsed = []
        for r in rows:
            if len(r) < 5 or not r[0].lower().endswith(".jpg"):
                continue
            k = int(Path(r[0].replace("\\", "/")).stem)

            def num(x):
                return float(x) if x.strip() else np.nan

            parsed.append((k, num(r[1]), num(r[2]), num(r[3]), num(r[4])))
        if not parsed:
            raise ValueError(f)
        a = np.asarray(parsed)
        frames = a[:, 0].astype(int)
        assert len(set(frames)) == len(frames) and frames.min() >= 0
        xy = np.full((frames.max() + 1, 2), np.nan)
        ev = np.full(len(xy), -1, int)
        vis = (
            (a[:, 1] > 0)
            & np.isfinite(a[:, 2:4]).all(1)
            & (a[:, 2:4] >= 0).all(1)
            & (a[:, 2:4] <= SIZE).all(1)
        )
        xy[frames[vis]] = a[vis, 2:4] / SIZE
        statuses = np.isin(a[:, 4], [0, 1, 2, 3])
        ev[frames[statuses]] = a[statuses, 4].astype(int)
        clips[(int(f.parent.name[4:]), int(f.stem[4:]))] = (xy, ev)
    assert len(clips) == 95
    return clips


def feature(xy, t):
    # Four-frame confirmation delay. Only coordinates at or before decision t are accessible.
    pp = np.full((15, 2), np.nan)
    lo = max(0, t - 14)
    pp[-(t - lo + 1) :] = xy[lo : t + 1]
    valid = np.isfinite(pp).all(1)
    if valid[6:11].sum() < 2 or valid[10:].sum() < 2:
        return None
    centre = 10
    nearest = min(np.flatnonzero(valid), key=lambda i: abs(i - centre))
    anchor = pp[nearest]
    pos = np.where(valid[:, None], pp - anchor, 0)
    v = []
    res = []
    spd = []
    for a, b in [(0, 7), (3, 10), (6, 10), (7, 11), (9, 13), (10, 14), (11, 14)]:
        idx = np.arange(a, b + 1)
        idx = idx[valid[idx]]
        if len(idx) >= 2:
            x = (idx - idx.mean()) / 30
            y = pp[idx] - np.mean(pp[idx], axis=0)
            vel = np.clip(x @ y / (x @ x), -4, 4)
            err = np.linalg.norm(y - x[:, None] * vel, axis=1).mean()
        else:
            vel = np.zeros(2)
            err = 0
        v.append(vel)
        res.extend([err, len(idx) / (b + 1 - a)])
        spd.append(np.linalg.norm(vel))
    turns = []
    for i, j in [(1, 5), (2, 5), (2, 6), (0, 6), (3, 6)]:
        u, w = v[i], v[j]
        turns.extend([*(w - u), float(u @ w / max(spd[i] * spd[j], 1e-6)), abs(spd[i] - spd[j])])
    heuristic = max(0, min(spd[2], spd[5])) * max(0, 1 - turns[6])
    return np.r_[anchor, pos.ravel() * 8, valid.ravel(), np.ravel(v), res, spd, turns], heuristic


def table(clips, part, augment=False, include_unlabeled=False):
    X = []
    Y = []
    meta = []
    H = []
    rng = np.random.default_rng(49)
    for key, (xy, ev) in clips.items():
        if key[0] not in SPLIT[part]:
            continue
        for mode in range(3 if augment else 1):
            p = xy.copy()
            if mode:
                p += rng.normal(0, mode * 1.1, p.shape) / SIZE
                p[rng.random(len(xy)) < (0.05 if mode == 1 else 0.15)] = np.nan
            for t in range(4, len(xy)):
                result = feature(p, t)
                if result is None or (ev[t - 4] < 0 and not include_unlabeled):
                    continue
                x, h = result
                X.append(x)
                H.append(h)
                meta.append((*key, t))
                Y.append(int(1 in ev[max(0, t - 5) : t - 2]))
    return np.asarray(X), np.asarray(Y), np.asarray(meta), np.asarray(H)


def events(ev, code):
    # Merge consecutive copies of one event label, if present.
    return [int(k) for k in np.flatnonzero(ev == code) if k == 0 or ev[k - 1] != code]


def score(clips, which, meta, prob, threshold):
    total = true = false = bounce_errors = bounces = 0
    lat = []
    examples = []
    for key, (xy, ev) in clips.items():
        if key[0] not in SPLIT[which]:
            continue
        hit = events(ev, 1)
        floor = events(ev, 2)
        total += len(hit)
        bounces += len(floor)
        pick = (meta[:, 0] == key[0]) & (meta[:, 1] == key[1]) & (prob >= threshold)
        last = -99
        used = set()
        wrong = set()
        for t in meta[pick, 2]:
            if t - last < 11:
                continue
            last = int(t)
            cand = t - 4
            eligible = [k for k in hit if k not in used and 0 < t - k <= 6 and abs(k - cand) <= 2]
            if eligible:
                k = min(eligible, key=lambda n: abs(cand - n))
                used.add(k)
                lat.append(int(t - k))
                true += 1
            else:
                wrong.update(k for k in floor if abs(k - cand) <= 2)
                false += 1
        bounce_errors += len(wrong)
        examples.append(
            {
                "game": key[0],
                "clip": key[1],
                "true_contacts": len(hit),
                "matched": len(used),
                "floor_mistakes": len(wrong),
            }
        )
    precision = true / (true + false) if true + false else 0.0
    recall = true / total if total else 0.0
    return {
        "contacts": total,
        "correct": true,
        "false": false,
        "precision": precision,
        "recall": recall,
        "bounces": bounces,
        "mistaken_bounces": bounce_errors,
        "delay_median_frames": float(np.median(lat)) if lat else None,
        "clips": examples,
        "pass": true >= 10
        and precision >= 0.95
        and recall >= 0.5
        and bounce_errors / max(1, bounces) <= 0.02,
    }


def choose(grid):
    passing = [(h, r) for h, r in grid if r["pass"]]
    if passing:
        return max(passing, key=lambda t: (t[1]["recall"], t[1]["precision"]))
    # Document a failed candidate for diagnosis. Its results can never authorize auto-triggering.
    return max(
        grid,
        key=lambda t: (
            2 * t[1]["precision"] * t[1]["recall"] / max(1e-6, t[1]["precision"] + t[1]["recall"])
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fit", "score"])
    a = p.parse_args()
    OUT.mkdir(exist_ok=True)
    labels = load()
    dump = lambda path, o: path.write_text(json.dumps(o, indent=2, allow_nan=False) + "\n")
    if a.stage == "fit":
        X, Y, _, _ = table(labels, "train", True)
        est = ExtraTreesClassifier(
            n_estimators=112,
            min_samples_leaf=3,
            max_depth=16,
            max_features=0.65,
            class_weight="balanced",
            n_jobs=4,
            random_state=49,
        )
        est.fit(X, Y)
        f = OUT / "events.pkl"
        f.write_bytes(pickle.dumps(est))
        X, _, meta, h = table(labels, "val")
        prob = est.predict_proba(X)[:, 1]
        cut, v = choose([(q, score(labels, "val", meta, prob, q)) for q in THRESH])
        hh, hv = choose(
            [
                (q, score(labels, "val", meta, h, q))
                for q in [0.03, 0.07, 0.12, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.6, 2]
            ]
        )
        dump(
            OUT / "hit-freeze.json",
            {
                "model": inventory.sha256_file(f),
                "threshold": cut,
                "heuristic_threshold": hh,
                "validation": v,
                "heuristic_validation": hv,
                "training_examples": len(Y),
                "protocol": inventory.sha256_file(
                    project_root() / "docs/benchmarks/racket-hit-protocol.json"
                ),
            },
        )
        print("frozen", cut, v["correct"], v["false"], v["pass"])
        return
    fr = json.loads((OUT / "hit-freeze.json").read_text())
    assert inventory.sha256_file(OUT / "events.pkl") == fr["model"] and fr[
        "protocol"
    ] == inventory.sha256_file(project_root() / "docs/benchmarks/racket-hit-protocol.json")
    with (OUT / "events.pkl").open("rb") as f:
        est = pickle.load(f)
    result = {"freeze": fr}
    X, _, meta, _ = table(labels, "val", include_unlabeled=True)
    result["validation_all_issue_times"] = score(
        labels, "val", meta, est.predict_proba(X)[:, 1], fr["threshold"]
    )
    for name, clips in [("official", labels), ("raw", raw_inputs(labels))]:
        X, _, meta, h = table(clips, "test", include_unlabeled=True)
        prob = est.predict_proba(X)[:, 1]
        result[name] = score(clips, "test", meta, prob, fr["threshold"])
        result["heuristic_" + name] = score(clips, "test", meta, h, fr["heuristic_threshold"])
    result["promote_automatic"] = bool(
        fr["validation"]["pass"] and result["official"]["pass"] and result["raw"]["pass"]
    )
    dump(OUT / "racket-hit-results.json", result)
    print([(k, result[k]["correct"], result[k]["false"]) for k in ("official", "raw")])


def raw_inputs(labels):
    result = {}
    for g in (9, 10):
        for c in (1, 2):
            xy, ev = labels[g, c]
            p = np.full_like(xy, np.nan)
            src = OUT / "raw" / f"game{g}-clip{c}.detections.json"
            r = json.loads(src.read_text())
            movie = OUT / "movies" / f"game{g}-clip{c}.mov"
            assert r["movieSHA256"] == inventory.sha256_file(movie)
            for a in r["observations"]:
                i = round(a["t"] * 30)
                if abs(a["t"] - i / 30) > 1e-4:
                    raise ValueError("Wrong source clock")
                if i < len(p) and a.get("x") is not None:
                    p[i] = [a["x"], a["y"]]
            result[g, c] = (p, ev)
    return result


if __name__ == "__main__":
    main()
