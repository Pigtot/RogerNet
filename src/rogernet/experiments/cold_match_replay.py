# Check the frozen early half-second forecast with raw video detections and later reviewed ATP centers.
import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np

from rogernet.acquisition.inventory import sha256_file
from rogernet.experiments.cold_start import AGES, SCALE, control, prefix, save, simple

DEV = {"FZVowjaH2Aw", "vqEQEFixXog"}


def collect(lib, rawdir):
    records = []
    for path in sorted(rawdir.glob("*.detections.json")):
        raw = json.loads(path.read_text())
        movie = lib / raw["movieFile"]
        ref = json.loads(movie.with_suffix(".roger.json").read_text())
        if raw["movieSHA256"] != sha256_file(movie) or ref["videoSHA256"] != raw["movieSHA256"]:
            raise ValueError("Movie mismatch")
        if (raw["width"], raw["height"]) != tuple(SCALE) or raw["chunkSeconds"] != 5:
            raise ValueError("Unexpected scanner geometry")
        # Packet timestamps printed as six decimal seconds can put the cutoff a fraction
        # of a microsecond before the detector mark for that very frame. Preserve its time base.
        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_packets",
                    "-show_entries",
                    "stream=time_base:packet=pts",
                    "-of",
                    "json",
                    str(movie),
                ]
            )
        )
        base = Fraction(probe["streams"][0]["time_base"])
        pts = np.sort([int(p["pts"]) * base.numerator / base.denominator for p in probe["packets"]])
        t = np.array([a["t"] for a in raw["observations"]])
        xy = np.array([[a["x"], a["y"]] for a in raw["observations"]]) * SCALE
        obs = [o for o in ref["observations"] if o.get("x") is not None and o.get("y") is not None]
        rt = np.array([a["t"] for a in obs])
        rxy = np.array([[a["x"], a["y"]] for a in obs]) * SCALE
        boundaries = np.unique(
            np.r_[0, raw["trackStarts"], t[np.r_[True, np.diff((t / 5).astype(int)) != 0]]]
        )
        cuts = np.unique(np.r_[0, raw["cuts"]])
        # These additional starts imitate opening a new excerpt part-way through one steady shot.
        starts = [("opening", s) for s in cuts] + [
            ("trim", s) for s in np.arange(4.0, pts[-1], 4.0) if s not in cuts
        ]
        for kind, start in starts:
            for i in np.unique(np.searchsorted(pts, start + np.array(AGES) - 1e-5)):
                if i >= len(pts) or pts[i] - start >= 1:
                    continue
                at = pts[i]
                row = {
                    "clip": movie.stem,
                    "group": movie.stem.split("-p")[0],
                    "kind": kind,
                    "frame": int(i),
                    "start": float(start),
                    "at": float(at),
                }
                records.append(row)
                if any(start < c <= at for c in cuts):
                    continue
                last = max(start, boundaries[boundaries <= at][-1])
                x = prefix(t, xy, last, at)
                row["eligible"] = x is not None
                if x is not None:
                    row["x"] = x
                # A known cut invalidates scoring, even if the automatic scanner missed it.
                # Reviewed cuts only enter grading after the prefix is constructed.
                if at + 0.5 > pts[-1] or any(
                    start < c <= at + 0.5 for c in np.r_[cuts, ref["cuts"]]
                ):
                    continue
                target = abs(rt - at - 0.5).argmin()
                if abs(rt[target] - at - 0.5) <= 0.06 + 1e-9:
                    row["target_t"] = float(rt[target])
                    row["target"] = rxy[target]
    return records


def run(out, endpoint, tool, resources):
    out.mkdir(parents=True, exist_ok=False)
    confirm = json.loads((endpoint / "result.json").read_text())
    if not (confirm["test"][0]["confirmed"] and confirm["choices"][0] == "native"):
        raise ValueError("A frozen, test-confirmed early half-second model is required")
    expected = json.loads((endpoint / "protocol.json").read_text())["native_weights"]
    for m, h in expected.items():
        assert sha256_file(resources / f"{m}.mlmodelc/weights/weight.bin") == h
    rows = collect(
        Path("outputs/Match Library"),
        Path("outputs/ball-heatmap/frozen-native-v1/raw"),
    )
    eligible = [r for r in rows if "x" in r]
    d = {"x": np.stack([r["x"] for r in eligible])}
    native = control(d, tool, resources, out, "raw")[:, 1]
    controls = simple(d, np.asarray(confirm["train_location_mean"]))
    for i, row in enumerate(eligible):
        if "target" not in row:
            continue
        preds = {
            "native": native[i],
            "hold": controls["hold"][i, 0],
            "velocity": controls["velocity"][i, 1],
            "training_mean": controls["training_mean"][1],
        }
        row["error_px"] = {k: float(np.linalg.norm(v - row["target"])) for k, v in preds.items()}

    def scores(selected):
        shared = [r for r in selected if "error_px" in r]
        return {
            "scheduled": len(selected),
            "eligible": sum("x" in r for r in selected),
            "marked": sum("target" in r for r in selected),
            "scored": len(shared),
            "distinct_scored_marks": len({(r["clip"], r["target_t"]) for r in shared}),
            "supplied_matches_scored": len({r["group"] for r in shared}),
            "mean_px": {
                k: float(np.mean([r["error_px"][k] for r in shared]))
                for k in ("native", "hold", "velocity", "training_mean")
            }
            if shared
            else {},
        }

    result = {
        "mode": "Raw-detection replay on frozen tracks. No reviewed mark entered an input. Synthetic trims reuse detections from a full-file scan; this does not test a fresh decoder or tracker.",
        "frozen_choice_sha256": sha256_file(endpoint / "freeze.json"),
        "clips": sorted({r["clip"] for r in rows}),
        "by_set": {
            split: {
                kind: scores(
                    [
                        r
                        for r in rows
                        if r["kind"] == kind and (split == "all" or r["clip"] not in DEV)
                    ]
                )
                for kind in ("opening", "trim")
            }
            for split in ("all", "detector_withheld")
        },
        "by_clip": {
            clip: {
                kind: scores([r for r in rows if r["clip"] == clip and r["kind"] == kind])
                for kind in ("opening", "trim")
            }
            for clip in sorted({r["clip"] for r in rows})
        },
        "issues": [{k: v for k, v in r.items() if k not in ("x", "target")} for r in rows],
    }
    save(out / "result.json", result)
    print(result["by_set"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--endpoints", type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument(
        "--resources", type=Path, default=Path("build/Local/RogerNet.app/Contents/Resources")
    )
    a = p.parse_args()
    run(a.out, a.endpoints, a.native, a.resources)
