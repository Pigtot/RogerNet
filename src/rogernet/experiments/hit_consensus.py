# Test whether nearby video frames agree about a past racket contact strongly enough for live use.
from __future__ import annotations

import argparse
import itertools
import json
import pickle
from dataclasses import asdict, dataclass

import numpy as np

from rogernet.acquisition.inventory import sha256_file
from rogernet.config import project_root
from rogernet.experiments import racket_hits as base

ROOT = project_root()
OUT = ROOT / "outputs/hit-consensus"
DOC = ROOT / "docs/benchmarks"
PROTOCOL = DOC / "hit-consensus-protocol.json"


def read(p):
    return json.loads(p.read_text())


def write(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


@dataclass(frozen=True)
class Rule:
    threshold: float
    window: int
    votes: int


def decisions(prob, rule):
    """Both times are source frame numbers: (time available, proposed past contact)."""
    out = []
    previous = -11
    for t in np.flatnonzero(prob >= rule.threshold):
        if t - previous < 11:
            continue
        start = max(0, t - rule.window + 1)
        span = prob[start : t + 1]
        voters = np.flatnonzero(span >= rule.threshold)
        if len(voters) < rule.votes:
            continue
        # Reverse for the latest tied maximum. Missing detections cast no votes.
        best = voters[::-1][np.argmax(span[voters[::-1]])]
        out.append((int(t), int(start + best - 4)))
        previous = t
    return out


def scores(model, xy):
    result = np.full(len(xy), np.nan)
    rows, ts = [], []
    for t in range(4, len(xy)):
        z = base.feature(xy, t)
        if z is not None:
            rows.append(z[0])
            ts.append(t)
    if rows:
        result[ts] = model.predict_proba(np.array(rows))[:, 1]
    return result


def summarize(clips):
    hits = sum(c["contacts"] for c in clips)
    good = sum(c["correct"] for c in clips)
    false = sum(c["false"] for c in clips)
    floor = sum(c["floor"] for c in clips)
    bad_floor = sum(c["bad_floor"] for c in clips)
    delays = [
        a["issue"] - a["actual"] for c in clips for a in c["decisions"] if a["actual"] is not None
    ]
    return {
        "contacts": hits,
        "correct": good,
        "false": false,
        "missed": hits - good,
        "floor": floor,
        "mistaken_bounces": bad_floor,
        "precision": good / max(1, good + false),
        "recall": good / max(1, hits),
        "median_delay_frames": float(np.median(delays)) if delays else None,
        "passes": bool(
            good >= 10
            and good / max(1, good + false) >= 0.95
            and good / max(1, hits) >= 0.5
            and bad_floor / max(1, floor) <= 0.02
        ),
    }


def grade(ev, alerts):
    hits, floor = base.events(ev, 1), base.events(ev, 2)
    used, bad_floor = set(), set()
    details = []
    for issued, proposed in alerts:
        eligible = [
            h for h in hits if h not in used and 0 < issued - h <= 6 and abs(proposed - h) <= 2
        ]
        matched = min(eligible, key=lambda h: abs(proposed - h)) if eligible else None
        if matched is None:
            bad_floor.update(k for k in floor if abs(k - proposed) <= 2)
        else:
            used.add(matched)
        details.append({"issue": issued, "proposed": proposed, "actual": matched})
    return {
        "contacts": len(hits),
        "correct": len(used),
        "false": len(alerts) - len(used),
        "floor": len(floor),
        "bad_floor": len(bad_floor),
        "decisions": details,
    }


def evaluate(inputs, rule):
    details = []
    for (g, c), (ev, chunks) in inputs.items():
        alerts = [
            (t + k, h + k)
            for k, v, seen in chunks
            for t, h in decisions(np.where(seen, v, np.nan) if rule.votes > 1 else v, rule)
        ]
        details.append(dict(game=g, clip=c, **grade(ev, alerts)))
    return {
        "total": summarize(details),
        "games": {
            str(g): summarize([c for c in details if c["game"] == g])
            for g in sorted({c["game"] for c in details})
        },
        "clips": details,
    }


def supplied(model, labels, games):
    return {
        key: (ev, [(0, scores(model, xy), np.isfinite(xy).all(1))])
        for key, (xy, ev) in labels.items()
        if key[0] in games
    }


def from_movies(model, labels, panel):
    result = {}
    for movie in sorted((panel / "movies").glob("*.mov")):
        g, c = map(int, movie.stem.replace("game", "").replace("clip", "").split("-"))
        xy, ev = labels[g, c]
        p = np.full_like(xy, np.nan)
        r = read(panel / "raw" / (movie.stem + ".detections.json"))
        assert r["movieSHA256"] == sha256_file(movie) and r["chunkSeconds"] == 5
        for a in r["observations"]:
            t = round(a["t"] * 30)
            assert abs(t / 30 - a["t"]) < 1e-5 and 0 <= t < len(p)
            if a.get("x") is not None:
                p[t] = [a["x"], a["y"]]
        bounds = sorted(
            {
                0,
                len(p),
                *range(0, len(p), 150),
                *(
                    int(np.ceil(t * 30 - 1e-7))
                    for t in r["cuts"] + r["trackStarts"]
                    if 0 <= t * 30 < len(p)
                ),
            }
        )
        result[g, c] = (
            ev,
            [
                (a, scores(model, p[a:b]), np.isfinite(p[a:b]).all(1))
                for a, b in itertools.pairwise(bounds)
            ],
        )
    if not result:
        raise ValueError("No raw clips")
    return result


def select(valid):
    choices = []
    for threshold in [k / 100 for k in range(45, 91, 5)]:
        for window in (2, 3, 4):
            for votes in range(2, min(3, window) + 1):
                rule = Rule(threshold, window, votes)
                r = evaluate(valid, rule)
                s = r["total"]
                ok = (
                    s["precision"] >= 0.97
                    and min(v["precision"] for v in r["games"].values()) >= 0.95
                    and s["recall"] >= 0.5
                    and s["mistaken_bounces"] / max(1, s["floor"]) <= 0.02
                )
                f1 = 2 * s["precision"] * s["recall"] / max(1e-12, s["precision"] + s["recall"])
                choices.append(
                    (
                        rule,
                        ok,
                        (s["recall"], s["precision"], -(s["median_delay_frames"] or 100), -window),
                        f1,
                        s,
                    )
                )
    passing = [v for v in choices if v[1]]
    selected = max(passing, key=lambda v: v[2]) if passing else max(choices, key=lambda v: v[3])
    return selected, [
        {"rule": asdict(v[0]), "selection_pass": v[1], "scores": v[4]} for v in choices
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["select", "evaluate"])
    args = ap.parse_args()
    weights = base.OUT / "events.pkl"
    assert sha256_file(weights) == read(base.OUT / "hit-freeze.json")["model"]
    with weights.open("rb") as f:
        model = pickle.load(f)
    labels = base.load()
    freeze = OUT / "frozen.json"
    if args.stage == "select":
        r, grid = select(supplied(model, labels, {2, 8}))
        write(
            freeze,
            {
                "rule": asdict(r[0]),
                "validation_pass": r[1],
                "weights_sha": sha256_file(weights),
                "protocol_sha": sha256_file(PROTOCOL),
                "classifier_sha": sha256_file(base.OUT / "ContactTiming.bin"),
                "grid": grid,
            },
        )
        print(r[0], r[1], r[4], flush=True)
        return
    z = read(freeze)
    assert z["protocol_sha"] == sha256_file(PROTOCOL) and z["weights_sha"] == sha256_file(weights)
    bypanel = {}
    extra = from_movies(model, labels, OUT)
    plan = read(ROOT / "data/inventory/plans/tracknet-additional-movies.json")
    assert set(extra) == {(row["game"], row["clip"]) for row in plan["clips"]}
    for name, inputs in [
        ("validation", supplied(model, labels, {2, 8})),
        ("test", supplied(model, labels, {9, 10})),
        ("original_raw", from_movies(model, labels, base.OUT)),
        ("additional_raw", extra),
    ]:
        bypanel[name] = {
            k: evaluate(inputs, rule)
            for k, rule in [("installed", Rule(0.6, 1, 1)), ("candidate", Rule(**z["rule"]))]
        }
    final = {
        "frozen_sha": sha256_file(freeze),
        "rule": z["rule"],
        "validation_rule_qualified": z["validation_pass"],
        "panels": bypanel,
        "accuracy_gate": z["validation_pass"]
        and all(v["candidate"]["total"]["passes"] for v in bypanel.values()),
    }
    # Raw frames and model inputs stay private. Output contains only source frame numbers and match counts.
    write(DOC / "hit-consensus-results.json", final)
    for k, v in bypanel.items():
        print(
            k,
            [
                (n, x["total"]["correct"], x["total"]["false"], x["total"]["contacts"])
                for n, x in v.items()
            ],
        )
    print("accuracy_gate", final["accuracy_gate"])


if __name__ == "__main__":
    main()
