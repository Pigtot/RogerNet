# Compare adjacent foot estimates at the same 240 paused movie times without treating missing feet as stationary.
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("outputs/pan-tracking")
FIELDS = ("nearFoot", "farFoot", "nearTarget", "farTarget")


def score():
    def read(name):
        return json.loads((ROOT / (name + ".json")).read_text())

    a, b = read("paused-players"), read("stable-players")
    assert a.keys() == b.keys() and len(a) == 10
    for clip in a:
        assert len(a[clip]) == len(b[clip]) == 24
        assert all(
            abs(x["t"] - (i + 84) / 12) < 0.00002 and x["t"] == y["t"]
            for i, (x, y) in enumerate(zip(a[clip], b[clip]))
        )
    report = {}
    for name, data in [("before", a), ("after", b)]:
        rows = [r for rr in data.values() for r in rr]
        both = lambda r: r["nearJoints"] > 0 and r["farJoints"] > 0
        movements = {}
        for k in FIELDS:
            pairs = [
                (clip, x, y)
                for clip, rr in data.items()
                for x, y in itertools.pairwise(rr)
                if k in x and k in y
            ]
            changes = [math.dist(x[k], y[k]) for _, x, y in pairs]
            peak = int(np.argmax(changes))
            movements[k] = {
                "available": sum(k in r for r in rows),
                "adjacent_pairs": len(pairs),
                "median_step_px": float(np.median(changes)),
                "p95_step_px": float(np.percentile(changes, 95)),
                "largest_step_px": changes[peak],
                "largest_clip": pairs[peak][0],
                "largest_start_s": pairs[peak][1]["t"],
            }
        report[name] = {
            "cutoffs": len(rows),
            "both_skeletons": sum(both(r) for r in rows),
            "timed_ball": sum(r["timedBall"] for r in rows),
            "all_three": sum(r["timedBall"] and both(r) for r in rows),
            "movements": movements,
        }
    clip = "KX7RO1Mz33c"
    idx = 18
    assert a[clip][idx]["t"] == 8.5
    report["diagnostic"] = {
        "clip": clip,
        "times": [r["t"] for r in a[clip][idx : idx + 3]],
        "jumps_px": {
            key: [
                math.dist(x["nearTarget"], y["nearTarget"])
                for x, y in zip(d[clip][idx : idx + 2], d[clip][idx + 1 : idx + 3])
            ]
            for key, d in [("before", a), ("after", b)]
        },
    }
    return report


if __name__ == "__main__":
    data = score()
    (Path("docs/benchmarks") / "pan-player-trails.json").write_text(
        json.dumps(data, indent=2) + "\n"
    )
    print(json.dumps(data, indent=2))
