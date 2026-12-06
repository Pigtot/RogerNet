# Separate already-observable flights from predictions required at or before the next return.
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from rogernet.data.ace_contacts import SCALE, load_release
from rogernet.experiments.ace_first_contact import write
from rogernet.experiments.contact_ranking import ROOT

OUT = ROOT / "outputs/flight-turn"


def summary(rows):
    issued = [r for r in rows if r["status"] == "issued"]
    return {
        "events": len(rows),
        "issued": len(issued),
        "native_joint_hits": sum(r["native_hit"] for r in issued),
        "candidate_joint_hits": sum(r["hit"] for r in issued),
        "native_mean_location_px": float(np.mean([r["native_px"] for r in issued]))
        if issued
        else None,
        "candidate_mean_location_px": float(np.mean([r["px"] for r in issued])) if issued else None,
    }


def main():
    seqs = {
        s.key: s for s in load_release()[0]
    }  # Reverify every input before attributing errors to source segments.
    strokes = {}
    for p in (ROOT / "data/raw/ace-bounce-coordinates/data").glob("trajectory_*"):
        m = json.loads((p / "info.json").read_text())
        hit = np.load(p / "hits.npy", allow_pickle=False)
        if not len(hit):
            continue
        a = int(m["start"])
        h = a + round(float(min(hit)) * 30)
        serve = int(np.load(p / "start_serve.npy", allow_pickle=False).item())
        key = (int(m["game"]), int(m["clip"]), h)
        if key in strokes:
            raise ValueError("Ambiguous source stroke")
        strokes[key] = (serve or a, bool(serve))
    results = {}
    for phase, name in [("validation", "val-0.7-events.json"), ("test", "test-events.json")]:
        paths = {
            (r["key"], r["tick"]): r
            for r in json.loads((OUT / (phase + "-paths.json")).read_text())
        }
        groups = defaultdict(list)
        for r in json.loads((OUT / name).read_text()):
            if r["status"] == "missing_ref":
                continue
            s = seqs[r["clip"]]
            h = r["contact_frame"]
            w = r["warning_frames"]
            issue = h - w
            start, serve = strokes[(s.game, int(s.key.split("/")[1]), h)]
            d = issue - start
            where = (
                "at_or_before"
                if d <= 0
                else "1_to_3_frames"
                if d <= 3
                else "4_to_9_frames"
                if d <= 9
                else "10_or_more_frames"
            )
            if r["status"] == "issued":
                b = np.array(paths[s.key, issue - s.first]["base"])
                r["native_px"] = float(np.linalg.norm(b[:2] * SCALE - s.xy[h - s.first]))
                r["native_hit"] = bool(r["native_px"] <= 15 and abs(b[2] - w / 30) <= 2 / 30 + 1e-9)
            for cat in [where, f"game_{s.game}", "serve" if serve else "other_shot"]:
                groups[str(w), cat].append(r)
        results[phase] = {f"{w}/{g}": summary(rows) for (w, g), rows in sorted(groups.items())}
    write(OUT / "context.json", results)


if __name__ == "__main__":
    main()
