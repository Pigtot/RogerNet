# Wrap inventoried TrackNet JPEG frames in QuickTime without re-encoding or altering the source clock.
import argparse
import json
import subprocess

import numpy as np

from rogernet.acquisition import inventory
from rogernet.acquisition.tracknet_events import REV, ROOT
from rogernet.config import inventory_dir, project_root
from rogernet.experiments.racket_hits import OUT, events, load
from rogernet.video.probe import frame_times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", choices=["original", "additional"], default="original")
    extra = parser.parse_args().panel == "additional"
    out = project_root() / "outputs/hit-consensus" if extra else OUT
    plan = json.loads(
        (
            inventory_dir()
            / (
                "plans/tracknet-additional-movies.json"
                if extra
                else "plans/tracknet-contact-movies.json"
            )
        ).read_text()
    )
    assert plan["revision"] == REV
    inv = inventory.load()
    labels = load()
    folder = out / "movies"
    folder.mkdir(parents=True, exist_ok=True)
    req = []
    for row in plan["clips"]:
        g, c = row["game"], row["clip"]
        base = ROOT / "video" / f"game{g}" / f"clip{c}"
        frames = sorted(base.glob("*.jpg"))
        assert [int(f.stem) for f in frames] == list(range(len(frames)))
        for f in frames:
            rec = inv[inventory.rel(f)]
            assert rec["revision"] == REV and rec["sha256"] == inventory.sha256_file(f)
        movie = folder / f"game{g}-clip{c}.mov"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-framerate",
                "30",
                "-start_number",
                "0",
                "-i",
                str(base / "%04d.jpg"),
                "-map",
                "0:v",
                "-c:v",
                "copy",
                str(movie),
            ],
            check=True,
        )
        pts = frame_times(movie)
        xy, ev = labels[g, c]
        assert (
            len(pts) == len(frames) == len(xy)
            and np.max(np.abs(pts - np.arange(len(pts)) / 30)) < 1e-5
        )
        req.append(
            {
                "name": movie.stem,
                "movie": str(movie),
                "sha256": inventory.sha256_file(movie),
                "hits": events(ev, 1),
                "bounces": events(ev, 2),
                "frames": len(frames),
            }
        )
    (out / "reference-hits.json").write_text(json.dumps(req, indent=2) + "\n")
    print(
        "Verified 30 Hz JPEG video for",
        sum(len(r["hits"]) for r in req),
        "source-labeled racket hits and",
        sum(len(r["bounces"]) for r in req),
        "bounces in",
        len(req),
        "original clips.",
    )


if __name__ == "__main__":
    main()
