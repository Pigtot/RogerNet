# Embed the two prepared spectator excerpts and their matching annotations in a Mac bundle.
import argparse
import hashlib
import json
import shutil
from pathlib import Path

CATALOG = Path(__file__).resolve().parents[1] / "docs/demos/atp/sources.json"


def embed(samples, target):
    catalog = json.loads(CATALOG.read_text())
    files = [samples / "FOOTAGE-LICENSES.txt"]
    for stem in ("vina", "djokovic"):
        movie = samples / f"{stem}.mp4"
        track = samples / f"{stem}.roger.json"
        feet = samples / f"{stem}.players.json"
        info = json.loads(track.read_text())
        players = json.loads(feet.read_text())
        digest = hashlib.sha256()
        with movie.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if (
            info["movieFile"] != movie.name
            or info["sourceVideoSHA256"] != catalog[stem]["sha256"]
            or not digest.hexdigest() == info["videoSHA256"] == players["videoSHA256"]
        ):
            raise ValueError(f"Movie, source and annotations do not match for {stem}")
        files.extend((movie, track, feet))
    if not files[0].read_text().strip():
        raise ValueError("The sample footage credits are empty")
    target.mkdir(parents=True, exist_ok=True)
    for file in files:
        shutil.copy2(file, target / file.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--allow-empty", action="store_true")
    args = parser.parse_args()
    # The empty, tracked input directory supports Xcode builds for user-imported movies.
    if args.allow_empty and not any(
        p for p in args.samples.iterdir() if not p.name.startswith(".")
    ):
        if args.target.exists():
            for stem in ("vina", "djokovic"):
                for suffix in ("mp4", "roger.json", "players.json"):
                    (args.target / f"{stem}.{suffix}").unlink(missing_ok=True)
            (args.target / "FOOTAGE-LICENSES.txt").unlink(missing_ok=True)
        args.target.mkdir(parents=True, exist_ok=True)
    else:
        embed(args.samples, args.target)
