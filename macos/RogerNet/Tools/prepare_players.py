# Generate local, video-aligned near/far player sidecars for a RogerNet match library.
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LIBRARY = ROOT / "outputs" / "Match Library"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--clip", action="append", help="Process only this movie stem, repeatable.")
    args = parser.parse_args()
    movies = sorted(
        path for path in args.library.iterdir() if path.suffix.lower() in {".mp4", ".mov", ".m4v"}
    )
    if args.clip:
        movies = [p for p in movies if p.stem in args.clip]
    if not movies:
        parser.error("No matching movies were found.")
    source = ROOT / "macos/RogerNet/RogerNet/Inference"
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        worker = Path(tmp) / "scan-players"
        subprocess.run(
            [
                "xcrun",
                "swiftc",
                "-O",
                "-swift-version",
                "5",
                "-module-cache-path",
                str(build / "swift-cache"),
                str(source / "BallForecaster.swift"),
                str(source / "BallProposals.swift"),
                str(source / "BallRanker.swift"),
                str(source / "VisionBallScanner.swift"),
                str(source / "PlayerMotionScanner.swift"),
                str(Path(__file__).with_name("scan_players.swift")),
                "-o",
                str(worker),
            ],
            check=True,
        )
        for movie in movies:
            sidecar = movie.with_suffix(".roger.json")
            meta = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
            with movie.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if meta.get("videoSHA256") and meta["videoSHA256"] != digest:
                raise ValueError(f"Movie changed since the observations were reviewed: {movie}")
            anchors = ROOT / "configs/match_library" / f"{movie.stem}.player-anchors.json"
            staged = Path(tmp) / f"{movie.stem}.players.json"
            cmd = [str(worker), str(movie), str(staged)]
            if anchors.is_file():
                if json.loads(anchors.read_text())["videoSHA256"] != digest:
                    raise ValueError(f"Reviewed player marks belong to a different edit of {movie}")
                cmd.append(str(anchors))
            subprocess.run(cmd, check=True)
            track = json.loads(staged.read_text())
            track["videoSHA256"] = digest
            track["observationSource"] = (
                "Vision ankle estimates and frame-reviewed foot positions"
                if anchors.is_file()
                else "Vision ankle estimates"
            )
            # Atomic publication keeps partially scanned or interrupted files out of the app.
            staged.write_text(json.dumps(track, separators=(",", ":")) + "\n")
            staged.replace(args.library / staged.name)
            print(f"Prepared {movie.stem} in {args.library}", flush=True)


if __name__ == "__main__":
    main()
