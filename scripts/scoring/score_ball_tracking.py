# Evaluate frozen blinded movie detections against the private frame-reviewed ATP library.
import argparse
import csv
import hashlib
import json
import statistics
from bisect import bisect_left
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from rogernet.evaluation.ball_tracking import (
    DEVELOPMENT,
    HELD_OUT,
    MAX_AGE,
    MAX_PAIR_GAP,
    RADII,
    TIME_EPS,
    match_observations,
    summarize,
    summarize_groups,
)
from rogernet.match_view.library import observations
from rogernet.video.probe import frame_times


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frames(library, ref, detections):
    movie = library / ref["movieFile"]
    if sha(movie) != ref["videoSHA256"]:
        raise ValueError(f"Local movie bytes changed for {movie}")
    pts = frame_times(movie)
    marks_path = (
        Path(__file__).resolve().parents[2] / "configs" / "match_library" / (movie.stem + ".csv")
    )
    marks = observations(marks_path, pts, ref["width"], ref["height"])
    if marks != ref["observations"]:
        raise ValueError(f"Reference differs from original frame-indexed review for {movie}")
    for row in detections:
        t = row["t"]
        i = bisect_left(pts, t - TIME_EPS)
        if i == len(pts) or abs(pts[i] - t) > TIME_EPS:
            raise ValueError(f"Detection {t} is not on a decoded video frame of {movie}")
    return len(pts), sha(marks_path)


def evaluate(library, raw, split):
    group = DEVELOPMENT if split == "development" else HELD_OUT
    rows, clips, sources = [], {}, set()
    for ref_file in sorted(library.glob("*.roger.json")):
        clip = ref_file.name.removesuffix(".roger.json")
        if not any(clip == match or clip.startswith(match + "-p") for match in group):
            continue
        ref = json.loads(ref_file.read_text())
        source = parse_qs(urlparse(ref["sourceURL"]).query)["v"][0]
        if source not in group or Path(ref["movieFile"]).stem != clip:
            raise ValueError(f"Sidecar has the wrong source match or movie name for {clip}")
        if clip in clips:
            raise ValueError(f"Duplicate reference {clip}")
        raw_file = raw / (clip + ".detections.json")
        result = json.loads(raw_file.read_text())
        if result["movieFile"] != ref["movieFile"] or result["movieSHA256"] != ref["videoSHA256"]:
            raise ValueError(f"Detection file has different movie identity for {clip}")
        if (
            any(result[key] != ref[key] for key in ("width", "height"))
            or abs(result["duration"] - ref["duration"]) > 0.12
        ):
            raise ValueError(f"Mismatched video geometry or duration for {clip}")
        if (result["chunkSeconds"], result["warmupSeconds"]) != (5, 1):
            raise ValueError(f"Incorrect production chunking for {clip}")
        marks = ref["observations"]
        detections = result["observations"]
        frames, mark_hash = verify_frames(library, ref, detections)
        # Historical baseline files predate association IDs. Its tracker also restarted in
        # every five-second chunk, so both variants impose the same chunk boundary rule.
        starts = set(result.get("trackStarts", []))
        chunks = {}
        for detection in detections:
            chunks.setdefault(int(detection["t"] / result["chunkSeconds"]), detection["t"])
        starts.update(chunks.values())
        decisions = list(
            match_observations(
                marks,
                detections,
                ref["cuts"],
                [*result["cuts"], *starts],
                ref["width"],
                ref["height"],
            )
        )
        for decision in decisions:
            decision.update(clip=clip, source=source)
        rows.extend(decisions)
        overlaps = {
            r["detection_t"]
            for r in decisions
            if r["policy"] == "exact_frame" and r["detection_t"] is not None
        }
        clips[clip] = {
            "match": source,
            "title": ref["title"],
            "width": ref["width"],
            "height": ref["height"],
            "duration": result["duration"],
            "review_csv_sha256": mark_hash,
            "video_frames": frames,
            "elapsed_s": result["elapsedSeconds"],
            "raw_detections": len(detections),
            "raw_outside_reviewed_frames": len(detections) - len(overlaps),
            "review_cuts": ref["cuts"],
            "detected_cuts": result["cuts"],
            "track_starts": sorted(starts),
            "movie_sha256": ref["videoSHA256"],
            "reference_sha256": sha(ref_file),
            "raw_sha256": sha(raw_file),
            "scan_sha256": result["executableSHA256"],
        }
        sources.add(source)
    expected_clips = 2 if split == "development" else 8
    if sources != group or len(clips) != expected_clips:
        raise ValueError(f"Incomplete {split} split: {len(clips)} clips, sources {sources}")
    if len({r["scan_sha256"] for r in clips.values()}) != 1:
        raise ValueError("Found mixed detector binaries in the same split")
    stats = {}
    for policy in ("exact_frame", "past_180ms"):
        selected = [r for r in rows if r["policy"] == policy]
        matches = summarize_groups(selected, "source")
        stats[policy] = {
            "all": summarize(selected),
            "clips": summarize_groups(selected, "clip"),
            "matches": matches,
            "equal_match_correct_over_visible": statistics.mean(
                m["correct_over_visible"] for m in matches.values()
            ),
            "equal_match_coverage": statistics.mean(m["coverage"] for m in matches.values()),
        }
    return {
        "split": split,
        "source_matches": sorted(sources),
        "time_rounding_s": TIME_EPS,
        "carry_seconds": MAX_AGE,
        "continuity_max_gap_s": MAX_PAIR_GAP,
        "location_tolerance_fractions_diagonal": list(RADII),
        "clips": clips,
        "scores": stats,
    }, rows


def markdown(report):
    split = report["split"]
    text = [
        f"# Raw ball tracking on the {split} split",
        "",
        (
            f"{len(report['clips'])} clips from {len(report['source_matches'])} source matches, "
            f"{sum(c['raw_detections'] for c in report['clips'].values())} raw detections. "
            f"{sum(c['raw_outside_reviewed_frames'] for c in report['clips'].values())} detections landed on frames without a reviewed row."
        ),
        "",
        (
            "The primary score checks the exact presentation timestamp (1 µs rounding allowance). A hit is within 1% of the image diagonal, "
            "22.0 px at 1920×1080. This generous tolerance accommodates a tiny or blurred ball and manual center selection. "
            "The sensitivity counts use 11.0 and 44.1 px. Each visible labeled frame is counted once, including abstentions. "
            "A second score carries the latest past detection for up to 180 ms, one sparse output interval. Neither rule crosses a "
            "reference or detected camera cut. Wrong locations are verified mismatches on visible frames. A blank reference means "
            "the reviewer could not locate the ball. Emissions on those frames and detections on unreviewed frames have unknown correctness. "
            "Continuity counts consecutive reviewed visible frames up to 350 ms apart within the same camera shot, with no blank row between. "
            "Both ends must meet the 22 px tolerance and the detector must keep the same scene. The denominator uses reference cuts alone. "
            "It measures the two sampled endpoints, leaving motion between them unverified."
        ),
        "",
        "| Policy and grouping | Correct at 11 / 22 / 44 px | Visible | Located | Wrong at 22 px | Blank with estimate / all blank | Pairs hit / eligible |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for policy, stats in report["scores"].items():
        groups = (
            [("All", stats["all"])]
            + [("Match " + k, v) for k, v in stats["matches"].items()]
            + [("Clip " + report["clips"][k]["title"], v) for k, v in stats["clips"].items()]
        )
        for name, score in groups:
            hits = " / ".join(str(score["correct_by_fraction_diagonal"][str(r)]) for r in RADII)
            text.append(
                f"| {policy} · {name} | {hits} | {score['visible']} | {score['visible_with_estimate']} | "
                f"{score['wrong_locations']} | {score['unreadable_with_estimate']} / {score['unreadable']} | "
                f"{score['hit_pairs']} / {score['eligible_pairs']} |"
            )
    return "\n".join(text) + "\n"


def head_to_head(prior, current):
    for key in (
        "split",
        "source_matches",
        "time_rounding_s",
        "carry_seconds",
        "continuity_max_gap_s",
        "location_tolerance_fractions_diagonal",
    ):
        if prior[key] != current[key]:
            raise ValueError(f"Reports differ on {key}")
    if prior["clips"].keys() != current["clips"].keys():
        raise ValueError("Reports evaluated different movies")
    for clip, original in prior["clips"].items():
        for key in ("movie_sha256", "reference_sha256", "review_csv_sha256"):
            if original[key] != current["clips"][clip][key]:
                raise ValueError(f"Changed {key} in {clip}")
    lines = [
        "# Detector comparison on the " + current["split"] + " split",
        "",
        (
            "Each pair of counts shows baseline → candidate. The review frames, spatial thresholds, "
            "camera-cut rules and source-match grouping are identical."
        ),
        "",
        "| Group | Visible | Located | Correct within 22 px | Wrong location | Both ends correct | Eligible pairs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for policy, scores in current["scores"].items():
        base = prior["scores"][policy]
        groups = [("All", base["all"], scores["all"])]
        for field in ("matches", "clips"):
            for key, score in scores[field].items():
                title = "Match " + key if field == "matches" else current["clips"][key]["title"]
                groups.append((title, base[field][key], score))
        for title, previous, new in groups:
            if (previous["visible"], previous["eligible_pairs"]) != (
                new["visible"],
                new["eligible_pairs"],
            ):
                raise ValueError(f"Different denominators for {title}")
            columns = [
                f"{policy} · {title}",
                str(new["visible"]),
                f"{previous['visible_with_estimate']} → {new['visible_with_estimate']}",
                f"{previous['correct_by_fraction_diagonal']['0.01']} → {new['correct_by_fraction_diagonal']['0.01']}",
                f"{previous['wrong_locations']} → {new['wrong_locations']}",
                f"{previous['hit_pairs']} → {new['hit_pairs']}",
                str(new["eligible_pairs"]),
            ]
            lines.append("| " + " | ".join(columns) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=Path("outputs/Match Library"))
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "heldout"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--baseline", type=Path, help="scores.json for the same split and references"
    )
    args = parser.parse_args()
    report, rows = evaluate(args.library, args.raw, args.split)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.out / "scores.md").write_text(markdown(report))
    with (args.out / "judgments.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    if args.baseline:
        comparison = head_to_head(json.loads(args.baseline.read_text()), report)
        (args.out / "comparison.md").write_text(comparison)
    print(markdown(report).splitlines()[8])


if __name__ == "__main__":
    main()
