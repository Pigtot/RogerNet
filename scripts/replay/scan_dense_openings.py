# Produce paired raw detector histories and verify inventory provenance without reading review marks.
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import subprocess
from pathlib import Path

from rogernet.acquisition.inventory import sha256_file
from rogernet.config import project_root

ROOT = project_root()
OUT = ROOT / "outputs/dense-openings"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scanner", type=Path, default=ROOT / "build/flight-ranking/scan")
    p.add_argument(
        "--resources",
        type=Path,
        default=Path.home() / "Applications/RogerNet.app/Contents/Resources",
    )
    p.add_argument("--part", choices=["train", "val", "test", "all"], default="all")
    a = p.parse_args()
    inv = json.loads((ROOT / "data/inventory/inventory.json").read_text())
    panel = json.loads((ROOT / "docs/benchmarks/raw-contact-panel.json").read_text())
    reserved = {r["group"] for r in panel["clips"]}
    base = ROOT / "data/raw/racketvision/tennis"
    parts = {
        k: [
            group + "_" + clip
            for group, clip in json.loads((base / "info" / (k + ".json")).read_text())
            if group not in reserved
        ]
        for k in ("train", "val", "test")
    }
    sets = [set(v) for v in parts.values()]
    assert len(set.union(*sets)) == sum(map(len, sets)) == 423
    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT / "scans"
    dest.mkdir(exist_ok=True)
    rank = a.resources / "BallRanker.json"
    heat = a.resources / "LocalStudy/VideoBallHeatmap.mlmodelc"
    heat_hash = hashlib.sha256()
    for f in sorted(heat.rglob("*")):
        if f.is_file():
            heat_hash.update(
                f.relative_to(heat).as_posix().encode() + bytes.fromhex(sha256_file(f))
            )
    source = {
        "scanner": sha256_file(a.scanner),
        "ranker": sha256_file(rank),
        "heatmap": heat_hash.hexdigest(),
        "parts": parts,
    }
    manifest = OUT / "scan-source.json"
    if manifest.is_file() and json.loads(manifest.read_text()) != source:
        raise ValueError("Detector or partition changed. Use a separate output directory.")
    manifest.write_text(json.dumps(source, indent=2) + "\n")
    ids = parts[a.part] if a.part != "all" else parts["val"] + parts["train"] + parts["test"]

    def scan(stem):
        movie = base / "videos" / (stem + ".mp4")
        record = inv[str(movie.relative_to(ROOT))]
        if sha256_file(movie) != record["sha256"]:
            raise ValueError("Changed movie " + stem)
        path = dest / (stem + ".detections.json")
        if not path.exists():
            result = subprocess.run(
                [
                    str(a.scanner),
                    str(movie),
                    str(dest),
                    "--ranker",
                    str(rank),
                    "--heatmap",
                    str(heat),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            if result.returncode:
                raise RuntimeError(stem + " " + result.stderr[-1500:])
        raw = json.loads(path.read_text())
        if (
            raw["movieSHA256"] != record["sha256"]
            or raw["executableSHA256"] != source["scanner"]
            or raw["appearanceModelSHA256"] != source["ranker"]
        ):
            raise ValueError("Unverified scan " + stem)
        return stem

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for n, _ in enumerate(pool.map(scan, ids), 1):
            if n % 20 == 0 or n == len(ids):
                print(f"Verified {n}/{len(ids)} video-only histories", flush=True)


if __name__ == "__main__":
    main()
