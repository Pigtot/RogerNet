# Score frozen three-second native forecast drawings against sparse, later ATP ball marks.
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

EPS = 1e-6  # The reference files round presentation timestamps to six decimal places.
MODELS = ("Transformer", "GRU", "PINN", "Repeat last")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def windows(clip, ref, native, stride):
    marks = [r for r in ref["observations"] if r.get("x") is not None and r.get("y") is not None]
    if len({r["t"] for r in marks}) != len(marks):
        raise ValueError(f"Duplicate visible reference timestamps in {clip}")
    traces = {r["tick"]: r for r in native["issued"]}
    if len(traces) != len(native["issued"]):
        raise ValueError(f"Duplicate trail cutoff in {clip}")
    for tick in range(0, math.floor((native["duration"] - 3) * 12) + 1, stride):
        issued = tick / 12
        end = issued + 3
        row = {"clip": clip, "tick": tick, "targets": [], "errors": {}, "bins": 0}
        if any(issued + EPS < c <= end + EPS for c in ref["cuts"]):
            row["status"] = "crosses_reference_cut"
            yield row
            continue
        selected = [r for r in marks if issued + EPS < r["t"] <= end + EPS]
        row["targets"] = [(clip, r["t"]) for r in selected]
        trace = traces.get(tick)
        if trace is None:
            row["status"] = "missing_forecast"
        elif trace["historyStart"] + EPS < max(
            (c for c in ref["cuts"] if c <= issued + EPS), default=0
        ):
            row["status"] = "history_before_reference_cut"
        elif not selected:
            row["status"] = "no_visible_review"
        else:
            if not 0 <= trace["historyStart"] <= issued + EPS or set(trace["paths"]) != set(
                MODELS[:-1]
            ):
                raise ValueError(f"Unmatched models or noncausal history at {clip} {issued}")
            row["status"] = "scored"
            leads = np.minimum([r["t"] - issued for r in selected], 3)
            truth = np.array([[r["x"] * 1920, r["y"] * 1080] for r in selected])
            row["bins"] = len(set(np.ceil(leads - EPS).clip(1, 3).astype(int)))
            for model in MODELS:
                if model == "Repeat last":
                    position = np.array(trace["anchor"])
                else:
                    line = np.asarray(trace["paths"][model])
                    if (
                        line[0, 0] != 0
                        or line[-1, 0] != 3
                        or np.any(np.diff(line[:, 0]) <= 0)
                        or not np.isfinite(line).all()
                        or not np.array_equal(line[0, 1:], trace["anchor"])
                    ):
                        raise ValueError("Unexpected native ribbon geometry")
                    # The Canvas draws straight chords between its sampled PCHIP vertices.
                    # Interpolate those exact chords at the later reviewed frame timestamps.
                    position = np.column_stack(
                        [np.interp(leads, line[:, 0], line[:, k]) for k in (1, 2)]
                    )
                row["errors"][model] = np.linalg.norm(truth - position, axis=1)
        yield row


def summarize(rows):
    scored = [r for r in rows if r["status"] == "scored"]
    usable = [r for r in rows if r["status"] != "crosses_reference_cut"]
    targets = [t for r in scored for t in r["targets"]]
    errors = {}
    for model in MODELS:
        if scored:
            errors[model] = {
                "mean_of_trace_means_px": float(
                    np.mean([np.mean(r["errors"][model]) for r in scored])
                ),
                "mean_across_mark_uses_px": float(
                    np.mean(np.concatenate([r["errors"][model] for r in scored]))
                ),
            }
    return {
        "scheduled_windows": len(rows),
        "same_shot_windows": len(usable),
        "windows_by_status": dict(sorted(Counter(r["status"] for r in rows).items())),
        "eligible_visible_mark_uses": sum(len(r["targets"]) for r in usable),
        "scored_visible_mark_uses": len(targets),
        "distinct_scored_frames": len(set(targets)),
        "repeated_scored_frame_uses": len(targets) - len(set(targets)),
        "scored_windows_with_marks_in_all_three_seconds": sum(r["bins"] == 3 for r in scored),
        "models": errors,
    }


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument(
        "--scores",
        type=Path,
        default=Path("outputs/ball-heatmap/frozen-native-v1/heldout/scores.json"),
    )
    p.add_argument("--library", type=Path, default=Path("outputs/Match Library"))
    p.add_argument("--out", type=Path, default=Path("docs/benchmarks/timed-ball-trails.json"))
    args = p.parse_args()
    original = json.loads(args.scores.read_text())
    if original["split"] != "heldout" or len(original["clips"]) != 8:
        raise ValueError("Expected eight frozen held-out movies")
    groups = {"nonoverlapping": [], "rolling_12hz": []}
    provenance = {}
    for clip, info in sorted(original["clips"].items()):
        ref_file = args.library / (clip + ".roger.json")
        trace_file = args.native / (clip + ".json")
        ref, native = json.loads(ref_file.read_text()), json.loads(trace_file.read_text())
        if (
            native["movieSHA256"] != info["movie_sha256"]
            or native["rawSHA256"] != info["raw_sha256"]
            or digest(ref_file) != info["reference_sha256"]
            or native["movieFile"] != ref["movieFile"]
            or (ref["width"], ref["height"]) != (1920, 1080)
        ):
            raise ValueError(f"Unmatched track, movie, geometry or reference file for {clip}")
        for name, stride in (("nonoverlapping", 36), ("rolling_12hz", 1)):
            groups[name].extend(windows(clip, ref, native, stride))
        provenance[clip] = {
            "movie_sha256": native["movieSHA256"],
            "raw_sha256": native["rawSHA256"],
            "reference_sha256": digest(ref_file),
            "native_traces_sha256": digest(trace_file),
        }
    result = {
        "method": "Causal curves frozen at one issue time, graded on reviewed visible targets in (cutoff, cutoff+3s]. "
        "The primary 0,3,6… second grid uses each target frame at most once. Each scored curve has "
        "at least one visible target. Pixel distances on the 1920x1080 Canvas are averaged within "
        "each curve, then across curves. 12 Hz sensitivity repeats future target frames across cutoffs.",
        "source_movies": 8,
        "source_matches": len(set(original["source_matches"])),
        "provenance": provenance,
        "frozen_tracking_scores_sha256": digest(args.scores),
        **{name: summarize(rows) for name, rows in groups.items()},
        "nonoverlapping_per_clip": {
            c: summarize([r for r in groups["nonoverlapping"] if r["clip"] == c])
            for c in provenance
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    for name in groups:
        print(
            name,
            result[name]["windows_by_status"],
            result[name]["scored_visible_mark_uses"],
            result[name]["models"],
        )


if __name__ == "__main__":
    main()
