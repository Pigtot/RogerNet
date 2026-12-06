# Compare raw-camera player identity, exact-frame independently marked joints, and forecast availability.
import argparse
import json
from bisect import bisect_right
from collections import Counter
from math import dist
from pathlib import Path

DEV = {"JRz7XyYkVyU", "KX7RO1Mz33c"}


def read(path):
    return json.loads(path.read_text())


def xy(p, size):
    return (p["x"] * size[0], p["y"] * size[1])


def joints(p):
    a = (p or {}).get("joints", [])
    return dict(zip(a[::2], a[1::2], strict=True))


def joint_check(row, reference, size, side):
    marks = reference[side]
    score = Counter()
    if "head_box" not in marks:
        return score
    points = joints(row.get(side + "Pose"))
    lo, hi = marks["head_box"]
    tolerance = 0.3 * dist(lo, hi)
    if "nose" in points:
        nose = xy(points["nose"], size)
        score["returned_noses"] += 1
        score["noses_inside_reviewed_head_box"] += int(
            all(min(a, b) <= q <= max(a, b) for q, a, b in zip(nose, lo, hi, strict=True))
        )
    for label, name in (("shoulders", "Shoulder"), ("knees", "Knee"), ("ankles", "Ankle")):
        if label not in marks:
            continue
        pair = marks[label]
        guess = [xy(points[s + name], size) for s in ["left", "right"] if s + name in points]
        err = min(
            ([dist(p, a) for p, a in zip(guess, ordered)] for ordered in [pair, pair[::-1]]),
            key=sum,
        )
        score["joint_visible"] += len(pair)
        score["joint_returned"] += len(err)
        score["joint_hits"] += sum(d <= tolerance for d in err)
        score["joint_total_px"] += sum(err)
    return score


def clip(raw, forecast, marks, joint):
    assert raw["sha256"] == marks["videoSHA256"] == joint["sha256"]
    rows, cuts = raw["observations"], raw["cuts"]
    ts = [r["t"] for r in rows]
    size = raw["width"], raw["height"]
    acc = Counter(
        rows=len(rows),
        near_pose=sum("nearPose" in r for r in rows),
        far_pose=sum("farPose" in r for r in rows),
        near_forecast=forecast["nearForecasts"],
        far_forecast=forecast["farForecasts"],
        paired_forecast=forecast["pairedForecasts"],
    )
    for side in ["near", "far"]:
        acc.update(
            {side + "_" + k: v for k, v in joint_check(forecast["spot"], joint, size, side).items()}
        )
    errors = {}
    for side in ["near", "far"]:
        previous = None
        for r in rows:
            foot = r.get(side)
            if (
                previous
                and foot
                and r["t"] - previous[0] <= 0.41
                and not any(previous[0] < c <= r["t"] for c in cuts)
            ):
                acc[side + "_jumps_gt192"] += int(dist(xy(foot, size), previous[1]) > 192)
                acc[side + "_steps"] += 1
            if foot:
                previous = (r["t"], xy(foot, size))
        for m in marks["observations"]:
            gt = m.get(side)
            j = bisect_right(ts, m["t"] + 1e-6) - 1
            scene = max([c for c in cuts if c <= m["t"]] or [0])
            raw_foot = (
                rows[j].get(side)
                if j >= 0 and 0 <= m["t"] - ts[j] + 1e-6 <= 0.221 and ts[j] >= scene
                else None
            )
            if gt is None:
                acc[side + "_unverified_marks"] += 1
                acc[side + "_returned_at_unverified"] += int(raw_foot is not None)
                continue
            acc[side + "_marks"] += 1
            if raw_foot is None:
                acc[side + "_missing"] += 1
                continue
            d = dist(xy(raw_foot, size), xy(gt, size))
            errors[(side, m["t"])] = d
            acc[side + "_returned"] += 1
            acc[side + "_within22"] += d <= 22
            acc[side + "_within48"] += d <= 48
            acc[side + "_over96"] += d > 96
            acc[side + "_total_px"] += d
    return acc, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ["before", "after", "replay_before", "replay_after", "review", "output"]:
        ap.add_argument(name, type=Path)
    a = ap.parse_args()
    marks = read(a.review / "pose_spot_check.json")["movies"]
    output = {"clips": {}, "groups": {}}
    for m in marks:
        stem = m["clip"]
        if not all(
            (d / (stem + ".json")).exists()
            for d in (a.before, a.after, a.replay_before, a.replay_after)
        ):
            continue
        scores, comparable, raws = {}, [], []
        for key, folder, replay in (
            ("before", a.before, a.replay_before),
            ("after", a.after, a.replay_after),
        ):
            raw = read(folder / (stem + ".json"))
            totals, errors = clip(
                raw,
                read(replay / (stem + ".json")),
                read(a.review / (stem + ".player-anchors.json")),
                m,
            )
            scores[key] = totals
            comparable.append(errors)
            raws.append(raw)
        base, new = (raw["observations"] for raw in raws)
        assert [r["t"] for r in base] == [r["t"] for r in new]
        assert raws[0]["cuts"] == raws[1]["cuts"]
        same = Counter()
        for r, s in zip(base, new, strict=True):
            same["near_foot_changes"] += int(r.get("near") != s.get("near"))
            same["near_joint_set_changes"] += int(
                joints(r.get("nearPose")) != joints(s.get("nearPose"))
            )
        first, last = comparable
        for mark in first.keys() & last.keys():
            side = mark[0]
            same[side + "_paired_marks"] += 1
            same[side + "_baseline_paired_total_px"] += first[mark]
            same[side + "_candidate_paired_total_px"] += last[mark]
        scores["paired"] = same
        output["clips"][stem] = dict(scores)
        for group in ("all", "development" if stem in DEV else "other_eight"):
            counters = output["groups"].setdefault(group, {k: Counter() for k in scores})
            for key, values in scores.items():
                counters[key].update(values)
    a.output.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
