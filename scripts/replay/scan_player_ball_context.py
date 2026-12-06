# Run the shipping player scanner and ball workers on the same pinned, unmarked source movies.
import argparse
import concurrent.futures
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from rogernet.acquisition.inventory import sha256_file
from rogernet.data.dense_openings import OUT as DENSE
from rogernet.data.dense_openings import ROOT

OUT = ROOT / "outputs/player-ball-context"


def signature(folder):
    digest = hashlib.sha256()
    for f in sorted(folder.rglob("*")):
        if f.is_file():
            digest.update(
                f.relative_to(folder).as_posix().encode() + b"\0" + bytes.fromhex(sha256_file(f))
            )
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--probe", type=Path, default=ROOT / "build/player-ball-context/replay")
    p.add_argument(
        "--resources",
        type=Path,
        default=Path.home() / "Applications/RogerNet.app/Contents/Resources",
    )
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    assert 1 <= args.workers <= 4
    parts = json.loads((DENSE / "scan-source.json").read_text())["parts"]
    files = sorted((ROOT / "outputs/pan-tracking/raw").glob("*.detections.json"))
    parts["atp"] = [
        r.name.split(".detections")[0] for r in files if r.name != "vina.detections.json"
    ]
    sets = [{s.split("_")[0] for s in parts[k]} for k in ("train", "val", "test")]
    reserved = {
        r["group"]
        for r in json.loads((ROOT / "docs/benchmarks/raw-contact-panel.json").read_text())["clips"]
    }
    assert len(set.union(*sets)) == sum(map(len, sets)) == 423 and not reserved & set.union(*sets)
    assert len(parts["atp"]) == 10
    out = OUT / "replay"
    out.mkdir(parents=True, exist_ok=True)
    h = sha256_file(args.probe)
    ids = ["LongForecast", "HalfSecondForecast"]
    meta = {
        "parts": parts,
        "models": {n: signature(args.resources / (n + ".mlmodelc")) for n in ids},
        "probe_sha256": h,
        "production_scanner_sha256": sha256_file(
            ROOT / "macos/RogerNet/RogerNet/Inference/PlayerMotionScanner.swift"
        ),
    }
    manifest = OUT / "sources.json"
    if manifest.exists() and json.loads(manifest.read_text()) != meta:
        raise ValueError("Existing scan belongs to different sources.")
    manifest.write_text(json.dumps(meta, indent=2) + "\n")
    jobs = []
    for part, names in parts.items():
        is_atp = part == "atp"
        for n in names:
            raw = (ROOT / "outputs/pan-tracking/raw" if is_atp else DENSE / "scans") / (
                n + ".detections.json"
            )
            movie = (
                ROOT / "outputs/Match Library"
                if is_atp
                else ROOT / "data/raw/racketvision/tennis/videos"
            ) / (n + ".mp4")
            dest = out / (n + ".json")
            if dest.is_file():
                cached = json.loads(dest.read_text())
                assert (
                    cached["probeSHA256"] == h
                    and cached["rawSHA256"] == sha256_file(raw)
                    and cached["movieSHA256"] == sha256_file(movie)
                )
                continue
            jobs.append({"name": n, "movie": str(movie), "raw": str(raw), "output": str(dest)})

    def worker(i):
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            listing = Path(tmp) / "jobs.json"
            listing.write_text(json.dumps(jobs[i :: args.workers]))
            with (OUT / ("worker-" + str(i) + ".log")).open("a") as log:
                subprocess.run(
                    [args.probe, args.resources, listing], stdout=log, stderr=log, check=True
                )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(worker, range(args.workers)))
    assert len(list(out.glob("*.json"))) == 433
    assert {n: signature(args.resources / (n + ".mlmodelc")) for n in ids} == meta["models"]
    print("Completed 433 source-matched native replays.")


if __name__ == "__main__":
    main()
