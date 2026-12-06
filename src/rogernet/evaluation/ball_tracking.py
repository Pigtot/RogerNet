# Score raw automatic ball observations at independent, frame-reviewed timestamps.
from __future__ import annotations

import itertools
import math
import statistics
from bisect import bisect_right
from collections import defaultdict

# Sidecars round frame timestamps to six decimal places. One microsecond handles that rounding.
TIME_EPS = 1e-6
MAX_AGE = 0.18
MAX_PAIR_GAP = 0.35
RADII = (0.005, 0.01, 0.02)
DEVELOPMENT = {"FZVowjaH2Aw", "vqEQEFixXog"}
HELD_OUT = {"-wE27MoX2AM", "AwtZ0me8P-A", "JRz7XyYkVyU", "KX7RO1Mz33c", "nrqXOFp1xJM"}


def match_observations(marks, detections, reference_cuts, detected_cuts, width, height):
    """Return two judgments per reviewed frame. Neither policy uses a later video frame."""
    times = [row["t"] for row in detections]
    if any(not math.isfinite(t) for t in times) or any(
        b <= a for a, b in itertools.pairwise(times)
    ):
        raise ValueError("Detections must have unique, increasing frame times")
    for row in detections:
        if not all(isinstance(row.get(k), (float, int)) and 0 <= row[k] <= 1 for k in ("x", "y")):
            raise ValueError("Detections must have finite coordinates within the displayed frame")
    cuts = sorted(set(reference_cuts) | set(detected_cuts))
    last_mark = None
    last_hit = {}
    for mark in marks:
        time = mark["t"]
        cut_index = bisect_right(cuts, time + TIME_EPS) - 1
        scene_start = cuts[cut_index] if cut_index >= 0 else 0.0
        index = bisect_right(times, time + TIME_EPS) - 1
        latest = (
            detections[index] if index >= 0 and times[index] >= scene_start - TIME_EPS else None
        )
        visible = mark.get("x") is not None and mark.get("y") is not None
        pair = (
            visible
            and last_mark is not None
            and last_mark.get("x") is not None
            and time - last_mark["t"] <= MAX_PAIR_GAP + TIME_EPS
            and not any(last_mark["t"] + TIME_EPS < t <= time + TIME_EPS for t in reference_cuts)
        )
        reset = pair and any(
            last_mark["t"] + TIME_EPS < t <= time + TIME_EPS for t in detected_cuts
        )
        for policy, max_age in (("exact_frame", 0.0), ("past_180ms", MAX_AGE)):
            row = latest if latest and time - latest["t"] <= max_age + TIME_EPS else None
            distance = None
            if visible and row:
                distance = math.hypot(
                    (mark["x"] - row["x"]) * width, (mark["y"] - row["y"]) * height
                )
            hit = distance is not None and distance <= 0.01 * math.hypot(width, height)
            yield {
                "policy": policy,
                "review_t": time,
                "review_visible": visible,
                "review_x": mark.get("x"),
                "review_y": mark.get("y"),
                "eligible_pair": pair,
                "hit_pair": bool(pair and not reset and last_hit.get(policy) and hit),
                "detection_t": row["t"] if row else None,
                "x": row["x"] if row else None,
                "y": row["y"] if row else None,
                "age_s": max(0, time - row["t"]) if row else None,
                "miss_px": distance,
                "miss_diagonal": distance / math.hypot(width, height)
                if distance is not None
                else None,
            }
            last_hit[policy] = hit
        last_mark = mark


def summarize(rows):
    located = [r for r in rows if r["miss_px"] is not None]
    visible = sum(r["review_visible"] for r in rows)
    null_emissions = sum(not r["review_visible"] and r["detection_t"] is not None for r in rows)
    distances = sorted(r["miss_px"] for r in located)
    hits = {str(radius): sum(r["miss_diagonal"] <= radius for r in located) for radius in RADII}
    eligible_pairs = sum(r["eligible_pair"] for r in rows)
    hit_pairs = sum(r["hit_pair"] for r in rows)

    def ratio(n, d):
        return n / d if d else None

    return {
        "reviewed_rows": len(rows),
        "visible": visible,
        "unreadable": len(rows) - visible,
        "unreadable_with_estimate": null_emissions,
        "visible_with_estimate": len(located),
        "visible_without_estimate": visible - len(located),
        "correct_by_fraction_diagonal": hits,
        "wrong_locations": len(located) - hits["0.01"],
        "coverage": ratio(len(located), visible),
        "correct_over_visible": ratio(hits["0.01"], visible),
        "correct_over_located": ratio(hits["0.01"], len(located)),
        "median_located_error_px": statistics.median(distances) if distances else None,
        "mean_located_error_px": statistics.mean(distances) if distances else None,
        "eligible_pairs": eligible_pairs,
        "hit_pairs": hit_pairs,
        "hit_pair_fraction": ratio(hit_pairs, eligible_pairs),
    }


def summarize_groups(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return {name: summarize(group) for name, group in sorted(groups.items())}


def grade_forecast_targets(marks, reference_cuts, forecasts, width, height, lead):
    """Join fixed native forecasts to exact reviewed target frames inside one camera shot."""
    selected = sorted((p for p in forecasts if p["horizon"] == lead), key=lambda p: p["target"])
    times = [p["target"] for p in selected]
    for mark in marks:
        target = mark["t"]
        if mark.get("x") is None or target < lead - TIME_EPS:
            continue
        cutoff = target - lead
        latest_cut = max((t for t in reference_cuts if t <= target + TIME_EPS), default=0.0)
        if latest_cut > cutoff + TIME_EPS:
            continue
        i = bisect_right(times, target + TIME_EPS) - 1
        p = selected[i] if i >= 0 and abs(times[i] - target) <= TIME_EPS else None
        if p and abs(p["cutoff"] - cutoff) > TIME_EPS:
            raise ValueError("Native forecasting and reviewed target cutoffs disagree")
        if p and (p["anchorTime"] > p["cutoff"] or p["historyStart"] > p["anchorTime"]):
            raise ValueError("Noncausal history in native forecast")
        old_shot = p is not None and p["historyStart"] < latest_cut - TIME_EPS
        distances = {}
        if p and not old_shot:
            for model, (x, y) in p["xy"].items():
                if not (math.isfinite(x) and math.isfinite(y)):
                    raise ValueError("Invalid model output")
                distances[model] = math.hypot(width * (x - mark["x"]), height * (y - mark["y"]))
        yield {
            "target": target,
            "cutoff": cutoff,
            "horizon": lead,
            "issued": p is not None,
            "uses_prior_shot": old_shot,
            "errors_px": distances,
        }
