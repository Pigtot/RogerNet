# Compare two native first-bounce replays with later, independently marked ground contacts.
import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

DEFAULT_MARKS = Path("docs/benchmarks/real-bounce-marks.json")
DEFAULT_COURTS = Path("configs/match_library/court_frames.json")
DEFAULT_RAW = Path("outputs/ball-heatmap/frozen-native-v1/raw")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(row, event, cutoff):
    """A missed issuance stays in the denominator. Never move to an easier issue time."""
    status = row["status"]
    if status not in {"no_calibration", "no_history", "no_landing", "issued"}:
        raise ValueError(f"Unknown replay status {status}")
    if status != "issued":
        return {"status": status}
    x, y, t = (float(row[k]) for k in ("x", "y", "contact"))
    if not all(map(math.isfinite, (x, y, t))) or not 0 <= row["lastDetection"] <= cutoff < t:
        raise ValueError("Noncausal observation, invalid contact or expired landing")
    distance = math.dist((x, y), event["ground_px"])
    lo, hi = event["time_range_s"]
    return {
        "status": status,
        "prediction": [x, y, t],
        "distance_px": distance,
        "signed_time_ms": 1000 * (t - event["seconds"]),
        "outside_radius_px": max(0, distance - event["radius_px"]),
        "outside_interval_ms": 1000 * max(0, lo - t, t - hi),
        "inside_both": distance <= event["radius_px"] and lo <= t <= hi,
    }


def summarize(rows):
    issued = [r for r in rows if r["status"] == "issued"]
    result = {
        "eligible": len(rows),
        "issued": len(issued),
        "status": dict(Counter(r["status"] for r in rows)),
        "inside_both": sum(r["inside_both"] for r in issued),
    }
    if issued:
        distances = [r["distance_px"] for r in issued]
        times = [abs(r["signed_time_ms"]) for r in issued]
        result.update(
            mean_px=statistics.mean(distances),
            median_px=statistics.median(distances),
            mean_abs_ms=statistics.mean(times),
            median_abs_ms=statistics.median(times),
            mean_signed_ms=statistics.mean(r["signed_time_ms"] for r in issued),
            mean_beyond_radius_px=statistics.mean(r["outside_radius_px"] for r in issued),
            mean_beyond_interval_ms=statistics.mean(r["outside_interval_ms"] for r in issued),
        )
    return result


def compare(rows):
    paired = [r for r in rows if r["baseline"]["status"] == r["candidate"]["status"] == "issued"]
    return {
        "all": {m: summarize([r[m] for r in rows]) for m in ("baseline", "candidate")},
        "paired": {m: summarize([r[m] for r in paired]) for m in ("baseline", "candidate")},
        "candidate_closer_px": sum(
            r["candidate"]["distance_px"] < r["baseline"]["distance_px"] for r in paired
        ),
        "candidate_closer_time": sum(
            abs(r["candidate"]["signed_time_ms"]) < abs(r["baseline"]["signed_time_ms"])
            for r in paired
        ),
    }


def score(args):
    marks = json.loads(args.marks.read_text())
    court_hash = digest(args.courts)
    if court_hash != marks["court_sha256"]:
        raise ValueError("Court alignment changed after labeling")
    streams = {}
    hashes = {}
    executables = {}
    for clip, movie in marks["movie_sha256"].items():
        raw = args.raw / f"{clip}.detections.json"
        raw_hash = digest(raw)
        reference = json.loads((args.library / f"{clip}.roger.json").read_text())
        if reference["videoSHA256"] != movie or digest(args.library / f"{clip}.mp4") != movie:
            raise ValueError(f"Changed movie for {clip}")
        streams[clip] = {"cuts": reference["cuts"]}
        hashes[clip] = {"raw": raw_hash}
        for model in ("baseline", "candidate"):
            path = getattr(args, model) / f"{clip}.json"
            data = json.loads(path.read_text())
            hashes[clip][model] = digest(path)
            if (
                data["rawSHA256"] != raw_hash
                or data["movieSHA256"] != movie
                or data["courtSHA256"] != court_hash
                or executables.setdefault(model, data["executableSHA256"])
                != data["executableSHA256"]
            ):
                raise ValueError(f"Mismatched replay for {clip}")
            ticks = {r["tick"]: r for r in data["issues"]}
            if len(ticks) != len(data["issues"]):
                raise ValueError(f"Duplicate issue tick for {clip}")
            streams[clip][model] = ticks

    records = []
    seen = set()
    for event in marks["events"]:
        clip, t = event["clip"], event["seconds"]
        if (clip, t) in seen:
            raise ValueError("Duplicate bounce")
        seen.add((clip, t))
        lo, hi = event["time_range_s"]
        if not lo <= t <= hi or event["radius_px"] <= 0:
            raise ValueError("Invalid contact uncertainty")
        if any(7 < c <= hi for c in streams[clip]["cuts"]):
            raise ValueError("Reference camera cut after court calibration")
        for lead in marks["lead_s"]:
            tick = math.floor((t - lead) * 12 + 1e-9)
            cutoff = tick / 12
            if not 7 <= cutoff < lo:
                raise ValueError("Issue must follow calibration and precede the contact interval")
            row = {
                "clip": clip,
                "split": event["split"],
                "contact_s": t,
                "lead_s": lead,
                "cutoff_s": cutoff,
            }
            for model in ("baseline", "candidate"):
                row[model] = measure(streams[clip][model][tick], event, cutoff)
            records.append(row)
    groups = {
        f"{split}_{lead:g}": compare(
            [r for r in records if r["split"] == split and r["lead_s"] == lead]
        )
        for split in sorted({r["split"] for r in records})
        for lead in marks["lead_s"]
    }
    return {
        "marks_sha256": digest(args.marks),
        "executables": executables,
        "hashes": hashes,
        "groups": groups,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--marks", type=Path, default=DEFAULT_MARKS)
    parser.add_argument("--courts", type=Path, default=DEFAULT_COURTS)
    parser.add_argument("--library", type=Path, default=Path("outputs/Match Library"))
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = score(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, group in report["groups"].items():
        print(name, group["all"])


if __name__ == "__main__":
    main()
