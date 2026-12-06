# Compare the two native renderer versions only on decoded source PTS present in both runs.
from __future__ import annotations

import argparse
import json
from bisect import bisect_right
from collections import Counter
from pathlib import Path


def states(trace):
    frames = {round(t["pts"], 6): t for t in trace["samples"] if t.get("pts") is not None}
    replay = trace["poseEvidence"]
    times = [row["t"] for row in replay]
    cuts = sorted(trace["poseCuts"])
    paints = sorted(
        [p for p in trace["paints"] if trace["playHost"] <= p["host"] <= trace["stopHost"]],
        key=lambda p: p["host"],
    )
    hosts = [p["host"] for p in paints]
    native = trace.get("nativePosePaints")
    native_frames = {round(p["displayedPTS"], 6): p for p in native or []}
    result = {}
    for stamp, frame in frames.items():
        pts = frame["pts"]
        i = bisect_right(times, pts + 1e-7) - 1
        cut = bisect_right(cuts, pts + 1e-7) - 1
        scene = cuts[cut] if cut >= 0 else 0
        row = replay[i] if i >= 0 else None
        possible = bool(
            row
            and row["t"] >= scene
            and pts - row["t"] <= 0.22
            and row["forecastNear"]
            and row["forecastFar"]
        )
        ages = (frame.get("nearPoseIssue"), frame.get("farPoseIssue"))
        if any(t is not None and t > pts + 1e-6 for t in ages):
            raise ValueError("The renderer returned a forecast from later than the decoded frame")
        ready = possible and all(t is not None and abs(t - row["t"]) <= 1e-6 for t in ages)
        p = bisect_right(hosts, frame["host"]) - 1
        draw = paints[p] if p >= 0 else {}
        figures = draw.get("nearLimbs", 0) > 0 and draw.get("farLimbs", 0) > 0
        ball = draw.get("longBallKnots", 0) >= 2 and draw.get("longBallIssue") is not None
        if native is None:
            presented = figures
            exact = (
                possible
                and presented
                and all(
                    abs(draw[side + "Target"] - 3 - row["t"]) <= 1e-6 for side in ("near", "far")
                )
            )
        else:
            event = native_frames.get(stamp, {})
            presented = all(
                (event.get(side) or {}).get("segments", 0) > 0 for side in ("near", "far")
            )
            exact = possible and presented and abs(event["issue"] - row["t"]) <= 1e-6
        result[stamp] = {
            "possible": possible,
            "ready": ready,
            "ready_with_ball": ready and frame["ball"],
            "canvas_figures": figures,
            "canvas_figures_and_ball": figures and ball,
            "presented_figures": presented,
            "presented_exact_pair": exact,
            "presented_exact_pair_and_ball": exact and ball,
            "unoccluded": frame["unoccluded"],
        }
    return result


def compare(before, after):
    if before["movie"] != after["movie"] or before["fps"] != after["fps"]:
        raise ValueError("The native trials must open the same movie and timebase")
    a, b = states(before), states(after)
    common = a.keys() & b.keys()
    counters = Counter(
        common_frames=len(common), before_only=len(a) - len(common), after_only=len(b) - len(common)
    )
    a_rows = {round(r["t"], 6): r for r in before["poseEvidence"]}
    b_rows = {round(r["t"], 6): r for r in after["poseEvidence"]}
    for t in a_rows.keys() & b_rows.keys():
        for side in ("near", "far"):
            field = side + "PoseFingerprint"
            if a_rows[t].get(field) and b_rows[t].get(field):
                counters["paired_native_joint_sets"] += 1
                counters["equal_native_joint_sets"] += int(a_rows[t][field] == b_rows[t][field])
    for t in sorted(common):
        for field in a[t]:
            counters["before_" + field] += int(a[t][field])
            counters["after_" + field] += int(b[t][field])
        for field in [
            "ready",
            "ready_with_ball",
            "canvas_figures",
            "canvas_figures_and_ball",
            "presented_figures",
            "presented_exact_pair",
            "presented_exact_pair_and_ball",
        ]:
            counters["gained_" + field] += int(b[t][field] and not a[t][field])
            counters["lost_" + field] += int(a[t][field] and not b[t][field])
        if a[t]["possible"] and b[t]["possible"]:
            counters["possible_in_both"] += 1
            counters["before_ready_when_possible_in_both"] += int(a[t]["ready"])
            counters["after_ready_when_possible_in_both"] += int(b[t]["ready"])
    return counters


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    clips = {}
    for path in sorted(args.after.glob("*.json")):
        clips[path.stem] = compare(
            json.loads((args.before / path.name).read_text()), json.loads(path.read_text())
        )
    if not clips:
        parser.error("No native playback traces found")
    totals = Counter()
    for counts in clips.values():
        totals.update(counts)
    args.output.write_text(json.dumps({"summary": totals, "clips": clips}, indent=2) + "\n")
