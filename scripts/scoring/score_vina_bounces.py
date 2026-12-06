# Score new raw-import bounces and detector locations only after native replay finishes.
import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from check_court_camera import MARKS, sha, vina_layout
from evaluate_shot_bounces import measure, summarize
from score_raw_forecasts import summarize as summarize_endpoints

from rogernet.evaluation import ball_tracking
from rogernet.video.probe import frame_times


def interpolation(replay, resources, reference, court, marks):
    # Send timestamps and original observations only. The native test withholds each
    # interior point and issues its reconstruction when the right neighbour arrives.
    samples = reference["observations"]
    payload = [{"name": "vina", "court": court, "width": 1920, "height": 1080, "marks": samples}]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "coordinates.json"
        path.write_text(json.dumps(payload))
        result = json.loads(subprocess.check_output([replay.resolve(), resources.resolve(), path]))
    values = result[0]["reconstructed"]
    near = [e["frame"] * 1001 / 30000 for e in marks["vina_contacts"]]
    groups = {"all": [], "within_one_source_frame_of_contact": []}
    for row in values:
        point = samples[row["index"]]
        xy = [1920 * point["x"], 1080 * point["y"]]
        error = {k: math.dist(row[k], xy) for k in ("line", "curve")}
        groups["all"].append(error)
        if min(abs(point["t"] - t) for t in near) <= 1001 / 30000 + 0.001:
            groups["within_one_source_frame_of_contact"].append(error)
    return {
        "replay_sha256": sha(replay),
        "groups": {
            key: {
                "count": len(rows),
                **{
                    f"mean_{k}_px": float(np.mean([v[k] for v in rows])) if rows else None
                    for k in ("line", "curve")
                },
            }
            for key, rows in groups.items()
        },
    }


def score(work, fixture, coordinate_replay, resources):
    marks = json.loads(MARKS.read_text())
    raw_file = work / "raw/vina.detections.json"
    raw = json.loads(raw_file.read_text())
    reference = json.loads((fixture / "vina.roger.json").read_text())
    movie = fixture / "vina.mp4"
    pts = np.asarray(frame_times(movie))
    assert len(pts) == 357 and np.max(abs(pts - np.arange(len(pts)) * 1001 / 30000)) < 0.0011
    assert (
        raw["movieSHA256"]
        == reference["videoSHA256"]
        == sha(movie)
        == marks["net_marks"][-1]["movie_sha256"]
    )
    assert (raw["width"], raw["height"], raw["cuts"]) == (1920, 1080, [])
    assert all(np.min(abs(pts - r["t"])) <= 0.0011 for r in raw["observations"])
    boundaries = set(raw["trackStarts"]) | set(raw["cuts"])
    chunks = {}
    for row in raw["observations"]:
        chunks.setdefault(int(row["t"] / raw["chunkSeconds"]), row["t"])
    boundaries.update(chunks.values())
    tracking = list(
        ball_tracking.match_observations(
            reference["observations"],
            raw["observations"],
            reference["cuts"],
            sorted(boundaries),
            1920,
            1080,
        )
    )
    sources = {
        p: ball_tracking.summarize([d for d in tracking if d["policy"] == p])
        for p in ("exact_frame", "past_180ms")
    }
    endpoint_file = work / "raw-endpoints/vina.forecasts.json"
    endpoints = json.loads(endpoint_file.read_text())
    assert endpoints["rawSHA256"] == sha(raw_file) and endpoints["movieSHA256"] == sha(movie)
    assert endpoints["frameCount"] == len(pts)
    long_positions = {}
    for lead in (3.0, 5.0):
        cases = list(
            ball_tracking.grade_forecast_targets(
                reference["observations"],
                reference["cuts"],
                endpoints["forecasts"],
                1920,
                1080,
                lead,
            )
        )
        long_positions[str(lead)] = summarize_endpoints(cases)
    geometry = work / "court-vina.json"
    assert json.loads(geometry.read_text()) == {
        "movies": {"vina": vina_layout(marks)},
        "calibrationSeconds": {"vina": 0},
    }
    versions = {}
    for name in ("before", "after"):
        replay = json.loads((work / f"vina-{name}/vina.json").read_text())
        assert (replay["movieSHA256"], replay["rawSHA256"], replay["courtSHA256"]) == (
            sha(movie),
            sha(raw_file),
            sha(geometry),
        )
        issues = replay["issues"]
        assert [r["tick"] for r in issues] == list(range(math.ceil(raw["duration"] * 12)))
        groups = {}
        for lead in (0.4, 0.2):
            rows = []
            for e in marks["vina_contacts"]:
                t = float(pts[e["frame"]])
                tic = math.floor((t - lead) * 12 + 1e-9)
                lo, hi = (float(pts[f]) for f in e["time_range_frames"])
                row = (
                    {"status": "no_earlier_frame"}
                    if tic < 0
                    else measure(issues[tic], dict(e, seconds=t, time_range_s=[lo, hi]), tic / 12)
                )
                rows.append(
                    dict(frame=e["frame"], seconds=t, cutoff_s=None if tic < 0 else tic / 12, **row)
                )
            groups[str(lead)] = {"summary": summarize(rows), "events": rows}
        versions[name] = {"executable_sha256": replay["executableSHA256"], "warnings": groups}
    return {
        "marks_sha256": sha(MARKS),
        "raw_sha256": sha(raw_file),
        "movie_sha256": sha(movie),
        "scan_executable_sha256": raw["executableSHA256"],
        "reference_sha256": sha(fixture / "vina.roger.json"),
        "detector_points": len(raw["observations"]),
        "camera": "Single static alignment measured on the initial frame of a moving handheld shot.",
        "tracking": sources,
        "native_endpoint_replay_sha256": endpoints["executableSHA256"],
        "raw_endpoint_file_sha256": sha(endpoint_file),
        "timed_positions": long_positions,
        "versions": versions,
        "reviewed_interpolation": interpolation(
            coordinate_replay, resources, reference, vina_layout(marks), marks
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("fixture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--coordinate-replay", required=True, type=Path)
    p.add_argument(
        "--resources", default=Path("build/Local/RogerNet.app/Contents/Resources"), type=Path
    )
    a = p.parse_args()
    a.output.write_text(
        json.dumps(
            score(a.work, a.fixture, a.coordinate_replay, a.resources), indent=2, allow_nan=False
        )
        + "\n"
    )
