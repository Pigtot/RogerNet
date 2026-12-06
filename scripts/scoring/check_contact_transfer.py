# Score the frozen ACE flight selector on the original raw-video ATP and Viña observations.
from __future__ import annotations

import argparse
import json
import math
import pickle
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from evaluate_shot_bounces import compare, measure
from score_camera_bounces import events_and_requests

from rogernet.experiments.ace_first_contact import write
from rogernet.experiments.contact_ranking import ROOT, choose, digest, feature, raw_feature_grid
from rogernet.video.probe import frame_times

OUT = ROOT / "outputs/flight-turn"
CHECK = ROOT / "docs/benchmarks/contact-turn-results.json"


def panel_inputs():
    panel = ROOT / "docs/benchmarks/raw-contact-panel.json"
    movie_rows = {
        r["group"]: r for r in json.loads(panel.read_text())["clips"] if r["panel"] == "development"
    }
    marks = ROOT / "docs/benchmarks/raw-contact-dev-marks.json"
    if digest(marks) != "1f6d95a06db1d11f8ed05fd76772e40aad3eaae87ab01eacf0db853e5064ecaf":
        raise ValueError("Ground-contact review changed after detector launch")
    reference = json.loads(marks.read_text())
    if digest(panel) != reference["panel_sha256"] or set(movie_rows) != {
        r["group"] for r in reference["events"]
    }:
        raise ValueError("Wrong reserved panel")
    events, requests = [], []
    for r in reference["events"]:
        movie = ROOT / movie_rows[r["group"]]["file"]
        if digest(movie) != r["movie_sha256"]:
            raise ValueError("Different movie")
        pts = frame_times(movie)
        i = r["contact_frame"]
        lo, hi = pts[max(0, i - 2)], pts[min(len(pts) - 1, i + 2)]
        events.append(
            {
                **r,
                "clip": movie.stem,
                "split": "development",
                "time_range_s": [lo, hi],
                "radius_px": math.hypot(r["width"], r["height"]) * 0.01,
            }
        )
        requests.append(
            {
                "movie": str(movie),
                "raw": str(
                    ROOT / "outputs/raw-contact-panel/scans" / (movie.stem + ".detections.json")
                ),
                "court": r["court"],
                "referenceTime": r["reference_time_s"],
                "ticks": sorted(
                    {math.floor((r["seconds"] - lead) * 12 + 1e-9) for lead in (0.4, 0.2)}
                ),
            }
        )
    return events, requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--development-panel", action="store_true")
    args = parser.parse_args()
    prefix = "reserved-development" if args.development_panel else "transfer"
    report = json.loads(CHECK.read_text())
    model = OUT / "research-ensemble.pkl"
    if digest(model) != report["candidate_sha256"]:
        raise ValueError("Local checkpoint differs from the frozen research model")
    net = pickle.loads(model.read_bytes())
    weight = report["test"]["weight"]
    events, requests = panel_inputs() if args.development_panel else events_and_requests()
    runs = []
    contexts = {}
    hashes = {}
    withheld = {}
    for req in requests:
        raw = json.loads(Path(req["raw"]).read_text())
        clip = Path(req["movie"]).stem
        if (
            raw["width"] != 1920
            or raw["height"] != 1080
            or raw["movieSHA256"] != digest(Path(req["movie"]))
        ):
            raise ValueError("Changed movie or coordinates")
        hashes[clip] = digest(Path(req["raw"]))
        obs = raw["observations"]
        chunk = -1
        starts = list(raw["trackStarts"])
        for m in obs:
            if int(m["t"] / raw["chunkSeconds"]) != chunk:
                chunk = int(m["t"] / raw["chunkSeconds"])
                starts.append(m["t"])
        for tick in req["ticks"]:
            t = tick / 12
            scene = max([0] + [s for s in raw["cuts"] if s <= t])
            c = req["court"]
            ref = req["referenceTime"]
            if t < ref or scene > ref or not c.get("start", 0) <= t < c.get("end", raw["duration"]):
                withheld[f"{clip}@{tick}"] = "no_current_court_calibration"
                continue
            start = max([scene] + [s for s in starts if s <= t])
            past = [m for m in obs if start <= m["t"] <= t]
            if not past:
                withheld[f"{clip}@{tick}"] = "no_past_observation"
                continue
            key = f"{clip}@{tick}"
            runs.append(
                {
                    "key": key,
                    "court": c,
                    "marks": past,
                    "ticks": [len(past) - 1],
                    "issueTime": t,
                    "sceneStart": scene,
                    "trackStart": start,
                }
            )
            contexts[key] = (c, past, t)
    ip, op = OUT / (prefix + "-inputs.json"), OUT / (prefix + "-paths.json")
    write(ip, runs)
    subprocess.run(
        [
            str(ROOT / "build/flight-ranking/replay"),
            str(Path.home() / "Applications/RogerNet.app/Contents/Resources"),
            str(ip),
            str(op),
            "--turns",
        ],
        check=True,
    )
    estimates = {}
    for row in json.loads(op.read_text()):
        if row.get("withheld"):
            withheld[row["key"]] = row["withheld"]
            continue
        c, marks, t = contexts[row["key"]]
        b, p = np.array(row["base"]), np.array(row["paths"]).reshape(-1, 9)
        x = feature(SimpleNamespace(xy=raw_feature_grid(marks, t), court=c), 29, b, p)
        if x is None:
            j = -1
        else:
            _, j = choose(b, p, net.predict([x])[0], weight)

        def make(xy, lead, t=t, marks=marks):
            return {
                "status": "issued",
                "lastDetection": marks[-1]["t"],
                "x": xy[0] * 1920,
                "y": xy[1] * 1080,
                "contact": t + lead,
            }

        base = make(b[3:5], b[2])
        estimates[row["key"]] = (base, base if j == -1 else make(p[j, 7:9], p[j, 2]))
    groups = {}
    for e in events:
        for lead in (0.4, 0.2):
            tick = math.floor((e["seconds"] - lead) * 12 + 1e-9)
            ab = estimates.get(f"{e['clip']}@{tick}", [{"status": "not_issued"}] * 2)
            groups.setdefault(f"{e['split']}_{lead}", []).append(
                {
                    "clip": e["clip"],
                    "tick": tick,
                    "baseline": measure(ab[0], e, tick / 12)
                    if ab[0]["status"] == "issued"
                    else ab[0],
                    "candidate": measure(ab[1], e, tick / 12)
                    if ab[1]["status"] == "issued"
                    else ab[1],
                }
            )
    result = {
        "frozen_model_sha256": digest(model),
        "weight": weight,
        "hashes_of_raw_detections": hashes,
        "scores": {k: compare(v) for k, v in groups.items()},
        "events": groups,
    }
    write(OUT / (prefix + "-withheld.json"), withheld)
    write(OUT / (prefix + "-results.json"), result)
    for key, table in result["scores"].items():
        print(key, table["all"])


if __name__ == "__main__":
    main()
