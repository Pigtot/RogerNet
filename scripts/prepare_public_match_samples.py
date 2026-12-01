# Build the native sample library from the two SHA-256-verified, licensed spectator movies.
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import subprocess
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote

import numpy as np

from rogernet.match_view.player_paths import read_player_marks
from rogernet.match_view.pro_overlay import read_marks

CATALOG = Path(__file__).resolve().parents[1] / "docs/demos/atp"
# Inclusive source-frame bounds and the initial playhead frame.
SAMPLES = {"vina": (480, 836, 600), "djokovic": (29, 186, 62)}


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def video_clock(path):
    result = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_entries",
            ("stream=codec_name,width,height,time_base,avg_frame_rate,duration_ts:"
            "frame=best_effort_timestamp"),
            "-of",
            "json",
            str(path),
        ]
    )
    media = json.loads(result)
    stream = media["streams"][0]
    tick = Fraction(stream["time_base"])
    times = [int(frame["best_effort_timestamp"]) * tick for frame in media["frames"]]
    if not times or any(a >= b for a, b in itertools.pairwise(times)):
        raise ValueError(f"Invalid presentation timestamps in {path.name}")
    return stream, times


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def xy(point):
    return None if point is None else {"x": float(point[0]), "y": float(point[1])}


def make_sample(key, info, raw_dir, stage):
    first, last, opening = SAMPLES[key]
    source = raw_dir / info["filename"]
    if sha256(source) != info["sha256"]:
        raise ValueError(f"{source} differs from the licensed original in sources.json")
    original, times = video_clock(source)
    dimensions = np.array(info["size"])
    if [original["width"], original["height"]] != dimensions.tolist():
        raise ValueError(f"Source dimensions do not match the frame annotations for {key}")
    if Fraction(original["avg_frame_rate"]) != Fraction(info["fps"]):
        raise ValueError(f"Unexpected source frame rate for {key}")
    ball = read_marks(CATALOG / f"{key}-marks.csv", dimensions, len(times))
    players = read_player_marks(CATALOG / f"{key}-players.csv", dimensions, len(times))
    if (
        min(ball) != first
        or max(ball) != last
        or not players
        or min(players) < first
        or max(players) > last
    ):
        raise ValueError(f"{key} annotations do not match the selected source interval")

    movie = stage / f"{key}.mp4"
    title = unquote(info["source_page"].split("/File:")[-1]).replace("_", " ")
    credit = f"{info['author']} · {info['license']} · {info['license_url']}"
    # Keep decoded frame identity and the WebM's actual millisecond clock, including its rounding.
    # The H.264 encoder uses the filter clock instead of rounding timestamps to nominal fps.
    tick = Fraction(original["time_base"])
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-vf",
            f"trim=start_frame={first}:end_frame={last + 1},setpts=PTS-STARTPTS,setsar=1",
            "-fps_mode",
            "passthrough",
            "-enc_time_base",
            "filter",
            "-video_track_timescale",
            str(tick.denominator),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "19",
            "-threads",
            "4",
            "-g",
            "24",
            "-pix_fmt",
            "yuv420p",
            "-an",
            "-map_metadata",
            "-1",
            "-metadata",
            f"title={info['title']} · {info['event']}",
            "-metadata",
            f"artist={info['author']}",
            "-metadata",
            f"copyright={credit}",
            "-metadata",
            f"comment=Silent excerpt of {title}. Source: {info['source_page']}",
            "-movflags",
            "+faststart",
            str(movie),
        ],
        check=True,
    )
    output, local = video_clock(movie)
    expected = [t - times[first] for t in times[first : last + 1]]
    if local != expected or (output["width"], output["height"]) != tuple(dimensions):
        raise ValueError(f"Transcoding changed a frame time, frame count, or image size for {key}")
    duration = float(int(output["duration_ts"]) * Fraction(output["time_base"]))

    def timestamp(i):
        return float(local[i - first])

    ball_rows = [{"t": timestamp(i), **(xy(point) or {})} for i, point in sorted(ball.items())]
    player_rows = [
        {"t": timestamp(i), "near": xy(near), "far": xy(far)}
        for i, (near, far) in sorted(players.items())
    ]
    # The selected opening must admit a causal ball forecast in the native application.
    start = timestamp(opening)
    prefix = [row for row in ball_rows if start - 1 <= row["t"] <= start][-8:]
    if start < 1 or sum("x" in row for row in prefix) < 2:
        raise ValueError(f"Opening view lacks enough past ball marks for {key}")
    shared = {"schema": 1, "cuts": [], "videoSHA256": sha256(movie)}
    save_json(
        stage / f"{key}.roger.json",
        {
            **shared,
            "title": info["title"],
            "subtitle": info["event"],
            "movieFile": movie.name,
            "source": f"{info['author']} · Wikimedia Commons · {info['license']}",
            "sourceURL": info["source_page"],
            "originalURL": info["original"],
            "originalTitle": title,
            "license": info["license"],
            "licenseURL": info["license_url"],
            "sourceVideoSHA256": info["sha256"],
            "sourceRevision": info["revision"],
            "sourceFirstFrame": first,
            "sourceLastFrame": last,
            "sourceStartTime": float(times[first]),
            "width": output["width"],
            "height": output["height"],
            "duration": duration,
            "startTime": start,
            "observationSource": "Frame-reviewed ball marks",
            "observations": ball_rows,
        },
    )
    save_json(
        stage / f"{key}.players.json",
        {
            **shared,
            "observationSource": "Frame-reviewed player feet",
            "observations": player_rows,
        },
    )
    print(
        f"{key}: {len(local)} aligned frames, {duration:.3f} s, opens at {start:.3f} s, "
        f"MP4 SHA-256 {shared['videoSHA256']}"
    )
    return (
        f"{movie.name} — {info['title']}, {info['event']}\n"
        f"Original work: {title}\nCreator: {info['author']}\nOriginal upload: {info['original']}\n"
        f"Wikimedia Commons copy: {info['source_page']}\n"
        f"Licence of the original and this excerpt: {info['license']} — {info['license_url']}\n"
        f"RogerNet selected frames {first}–{last} inclusive, removed audio, and converted the video "
        "to H.264. Ball and foot annotations are stored separately so the app can draw overlays."
    )


def main():
    parser = argparse.ArgumentParser(description="Prepare the two licensed clips for the Mac app.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="Directory containing the original acquired WebM files",
    )
    parser.add_argument("--output", type=Path, required=True, help="Destination MatchSample folder")
    args = parser.parse_args()
    catalog = json.loads((CATALOG / "sources.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as temp:
        stage = Path(temp)
        credits = [make_sample(key, catalog[key], args.source_dir, stage) for key in SAMPLES]
        (stage / "FOOTAGE-LICENSES.txt").write_text(
            "RogerNet sample footage\n\n" + "\n\n".join(credits) + "\n"
        )
        for path in stage.iterdir():
            path.replace(args.output / path.name)


if __name__ == "__main__":
    main()
