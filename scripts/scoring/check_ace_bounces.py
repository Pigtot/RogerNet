# Compare the unchanged native flight and interpolation code with four publisher-labeled tennis shots.
import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/raw/ace-trajectories-sample/data"
REVISION = "c8a06264b2583d5c145decbb930d471450492388"
WARNINGS = (0.4, 0.2)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(folder, inventory):
    def checked(name):
        path = folder / name
        row = inventory[str(path.relative_to(ROOT))]
        if row["revision"] != REVISION or row["sha256"] != digest(path):
            raise ValueError(f"Changed data in {path}")
        return path

    def array(name):
        return np.load(checked(f"{name}.npy"), allow_pickle=False)

    # The camera's principal point is (640, 360) in each sample. Court length is the
    # first world axis, increasing toward the near baseline; width is the second.
    k, m = array("Mint"), array("Mext")
    if k.shape != (3, 4) or m.shape != (4, 4) or not np.allclose(k[:2, 2], [640, 360]):
        raise ValueError("Unexpected camera format")
    scale = np.array([1280, 720])
    corners = []
    for length, width in ((-6.4, -4.115), (-6.4, 4.115), (6.4, -4.115), (6.4, 4.115)):
        p = k @ m @ [length, width, 0, 1]
        xy = p[:2] / p[2] / scale
        if p[2] <= 0 or np.any(xy < 0) or np.any(xy > 1):
            raise ValueError("Service corner is outside the calibrated image")
        corners.append({"x": xy[0], "y": xy[1]})
    times, positions = array("times"), array("r_img")
    if positions.shape != (len(times), 3) or not np.allclose(np.diff(times), 1 / 30):
        raise ValueError("Unexpected source cadence or track shape")
    marks = []
    for t, (x, y, visibility) in zip(times, positions, strict=True):
        marks.append(
            {
                "t": t,
                "x": x / scale[0] if visibility else None,
                "y": y / scale[1] if visibility else None,
            }
        )
    # Only these fields cross into native inference. Spin and bounce times never enter it.
    shot = {
        "name": folder.name,
        "width": 1280,
        "height": 720,
        "court": {"corners": corners, "serviceLines": True},
        "marks": marks,
    }
    reference = {
        "game": json.loads(checked("info.json").read_text())["game"],
        "times": times,
        "positions": positions,
        "contacts": array("hits"),
    }
    return shot, reference


def mean(values):
    return sum(values) / len(values) if values else None


def summarize(responses, refs):
    events, all_linear, all_curve, bounce_curve, bounce_linear = [], [], [], [], []
    for r in responses:
        ref = refs[r["name"]]
        times, pos = ref["times"], ref["positions"]
        if not np.array_equal(times, [i["time"] for i in r["issues"]]):
            raise ValueError("Issue times drifted from the source")
        for recon in r["reconstructed"]:
            idx = recon["index"]
            actual = pos[idx, :2]
            curve, line = (math.dist(actual, recon[k]) for k in ("curve", "line"))
            all_curve.append(curve)
            all_linear.append(line)
            if np.any(abs(ref["contacts"] - times[idx]) < 1e-8):
                bounce_curve.append(curve)
                bounce_linear.append(line)
        for contact in ref["contacts"]:
            idx = np.flatnonzero(np.isclose(times, contact, rtol=0, atol=1e-8))
            if len(idx) != 1 or not pos[idx[0], 2]:
                raise ValueError("Contact did not coincide with a visible ball label")
            actual = pos[idx[0], :2]
            for warning in WARNINGS:
                eligible = np.flatnonzero(times <= contact - warning + 1e-9)
                row = {
                    "shot": r["name"],
                    "game": ref["game"],
                    "contact_s": contact,
                    "warning_s": warning,
                }
                events.append(row)
                if not len(eligible):
                    row["status"] = "no_earlier_frame"
                    continue
                issue = r["issues"][eligible[-1]]
                row.update(issue_s=issue["time"], status=issue["status"])
                if issue["status"] != "issued":
                    continue
                row["signed_time_error_s"] = issue["contactTime"] - contact
                row["impact_center_error_px"] = math.dist(issue["impactCenter"], actual)
                # Isolate the rebound's *displacement*, removing the miss at first contact.
                follow = np.flatnonzero(abs(times - contact - 0.1) < 1e-8)
                if "rebound100ms" in issue and len(follow) and pos[follow[0], 2]:
                    true_delta = pos[follow[0], :2] - actual
                    estimated_delta = np.subtract(issue["rebound100ms"], issue["impactCenter"])
                    row["rebound_displacement_error_px_at_100ms"] = math.dist(
                        estimated_delta, true_delta
                    )
    summaries = []
    for warning in WARNINGS:
        rows = [e for e in events if e["warning_s"] == warning]
        issued = [e for e in rows if e["status"] == "issued"]
        summaries.append(
            {
                "warning_s": warning,
                "marked": len(rows),
                "issued": len(issued),
                "mean_impact_center_error_px": mean([e["impact_center_error_px"] for e in issued]),
                "mean_absolute_time_error_s": mean([abs(e["signed_time_error_s"]) for e in issued]),
            }
        )
    return {
        "source_revision": REVISION,
        "coordinate_size": [1280, 720],
        "uncertainty": "one small pre-existing sample",
        "marks": sum(len(ref["times"]) for ref in refs.values()),
        "games": len({r["game"] for r in refs.values()}),
        "all_frame_issues_by_shot": {
            r["name"]: dict(Counter(i["status"] for i in r["issues"])) for r in responses
        },
        "events": events,
        "forecast": summaries,
        "interpolation": {
            "mark_count": len(all_curve),
            "curve_mean_px": mean(all_curve),
            "linear_mean_px": mean(all_linear),
            "contact_count": len(bounce_curve),
            "contact_curve_mean_px": mean(bounce_curve),
            "contact_linear_mean_px": mean(bounce_linear),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument(
        "--resources", type=Path, default=ROOT / "build/Local/RogerNet.app/Contents/Resources"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    inventory = json.loads((ROOT / "data/inventory/inventory.json").read_text())
    catalog = {
        folder.name: inputs(folder, inventory) for folder in sorted(SOURCE.glob("trajectory_*"))
    }
    if len(catalog) != 4:
        raise ValueError("This baseline requires the four fixed sample shots")
    with tempfile.TemporaryDirectory() as directory:
        payload = Path(directory) / "coordinates.json"
        payload.write_text(json.dumps([s for s, _ in catalog.values()]))
        refs = {name: ref for name, (_, ref) in catalog.items()}

        def run(extra):
            response = json.loads(
                subprocess.check_output(
                    [args.replay.resolve(), args.resources.resolve(), payload, *extra]
                )
            )
            if len(response) != len(catalog) or {r["name"] for r in response} != catalog.keys():
                raise ValueError("Incomplete native replay")
            return summarize(response, refs)

        result = run([])
        alternative = run(["--short-prefix"])
    assert alternative["interpolation"] == result["interpolation"]
    result["exploratory_short_prefix"] = {
        k: alternative[k] for k in ("events", "forecast", "all_frame_issues_by_shot")
    }
    result["model_weights_sha256"] = {
        model: digest(args.resources / f"{model}.mlmodelc/weights/weight.bin")
        for model in ("LongForecast", "HalfSecondForecast")
    }
    result["flight_solver_sha256"] = digest(
        ROOT / "macos/RogerNet/RogerNet/Inference/CourtFlight.swift"
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
