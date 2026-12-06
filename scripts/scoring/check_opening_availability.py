# Compare research coverage with the installed Core ML decisions on each unreviewed issue time.
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from rogernet.data.dense_openings import OUT, ROOT, installed, latest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--probe", type=Path, default=ROOT / "build/dense-openings/availability")
    p.add_argument(
        "--resources",
        type=Path,
        default=Path.home() / "Applications/RogerNet.app/Contents/Resources",
    )
    args = p.parse_args()
    parts = json.loads((OUT / "scan-source.json").read_text())["parts"]
    names = parts["val"] + parts["test"]
    paths = [OUT / "scans" / (n + ".detections.json") for n in names]
    paths += sorted(
        p
        for p in (ROOT / "outputs/pan-tracking/raw").glob("*.detections.json")
        if p.name != "vina.detections.json"
    )
    native = OUT / "native-masks.json"
    subprocess.run([args.probe, args.resources, native, *paths], check=True)
    audits = {a["id"]: a["states"] for a in json.loads(native.read_text())}
    counts = np.zeros(3, int)
    mismatches = []
    for p in paths:
        r = json.loads(p.read_text())
        name = p.name.removesuffix(".detections.json")
        times = np.array([v["t"] for v in r["observations"]])
        xy = np.array(
            [[v.get("x", np.nan), v.get("y", np.nan)] for v in r["observations"]], float
        ).reshape(-1, 2)
        starts = set(r["trackStarts"])
        chunk = -1
        for t in times:
            if int(t / r["chunkSeconds"]) != chunk:
                chunk = int(t / r["chunkSeconds"])
                starts.add(t)
        bounds = np.array(sorted(starts))
        states = audits[name]
        assert len(states) == math.ceil(r["duration"] * 12)
        for tick, swift in enumerate(states):
            t = tick / 12
            scene = latest(r["cuts"], t)
            a = np.searchsorted(times, max(scene, latest(bounds, t), t - 1 - 1e-5))
            b = np.searchsorted(times, t, side="right")
            mask = installed(times[a:b], xy[a:b], t, scene)
            expected = 2 if mask[2] else int(mask[1])
            if swift != expected:
                mismatches.append([name, tick, swift, expected])
            counts[swift] += 1
    assert len(paths) == len(audits) == 83
    result = {
        "movies": len(paths),
        "ticks": int(counts.sum()),
        "silent_half_full": counts.tolist(),
        "disagreements": len(mismatches),
        "examples": mismatches[:12],
    }
    (OUT / "native-parity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
    if mismatches:
        raise SystemExit("Native availability differs from the research classification.")


if __name__ == "__main__":
    main()
