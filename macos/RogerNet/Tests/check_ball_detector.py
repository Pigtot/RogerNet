# Check past-only detection, camera resets, chunk warmup, and positions on an unmarked movie.
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

WIDTH, HEIGHT, FPS = 400, 240, 30
CUT = 95
FUTURE = 120


def render(movie, changed_ending):
    yy, xx = np.ogrid[:HEIGHT, :WIDTH]
    truth = {}
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "10",
        "-g",
        "1",
        "-bf",
        "0",
        str(movie),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for frame in range(210):
            picture = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
            picture[:] = (58, 85, 132) if frame < CUT else (148, 77, 37)
            if changed_ending and frame >= FUTURE:
                picture[:] = (24, 33, 47)
            # A bright stationary distractor and court line never become ball observations.
            picture[8:16, 7:62] = (247, 248, 235)
            picture[190:192, 45:357] = (229, 233, 223)
            if frame < 85:
                x, y = 45 + 3 * frame, 62 + int((frame - 42) ** 2 * 0.018)
            elif frame >= CUT + 7:
                age = frame - CUT - 7
                x, y = 362 - 3 * age, 65 + int((age - 51) ** 2 * 0.02)
            else:
                x, y = None, None
            if x is not None and not (changed_ending and frame >= FUTURE):
                picture[(xx - x) ** 2 + (yy - y) ** 2 <= 2.5**2] = (220, 237, 217)
                truth[frame] = (x, y)
            encoder.stdin.write(picture.tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("Cannot encode the synthetic timing fixture.")
    return truth


def check_broadcast_prefix(exporter, ranker, source, folder, heatmap=None):
    """A short intra-coded broadcast pair has identical pixels before the edit."""
    boundary = 5.5  # Compare through the second independent scanner chunk.
    options = ["--ranker", ranker.resolve()]
    if heatmap:
        options += ["--heatmap", heatmap.resolve()]
    prefixes = []
    bare = None
    for changed in (False, True):
        movie = folder / ("broadcast-edited.mp4" if changed else "broadcast-original.mp4")
        filters = (
            ["-vf", f"drawbox=w=iw:h=ih:color=black:t=fill:enable='gte(t,{boundary})'"]
            if changed
            else []
        )
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                "4",
                "-i",
                source,
                "-t",
                "7",
                "-an",
                *filters,
                "-c:v",
                "libx264",
                "-g",
                "1",
                "-bf",
                "0",
                "-qp",
                "16",
                movie,
            ],
            check=True,
        )
        subprocess.run([exporter, movie, folder, *options], check=True)
        result = json.loads(movie.with_suffix(".detections.json").read_text())
        assert min(result["width"], result["height"]) >= 1080
        prefix = (
            [r for r in result["observations"] if r["t"] < boundary],
            [t for t in result["cuts"] if t < boundary],
            [t for t in result["trackStarts"] if t < boundary],
        )
        assert any(r["t"] >= 5 for r in prefix[0]), "No learned centers after chunk warmup."
        prefixes.append(prefix)
        if not changed:
            subprocess.run([exporter, movie, folder], check=True)
            bare = json.loads(movie.with_suffix(".detections.json").read_text())["observations"]
            assert [r for r in bare if r["t"] < boundary] != prefix[0], "Full-HD path fell back."
            if heatmap:
                subprocess.run([exporter, movie, folder, "--ranker", ranker.resolve()], check=True)
                tree = json.loads(movie.with_suffix(".detections.json").read_text())["observations"]
                assert [r for r in tree if r["t"] < boundary] != prefix[0], (
                    "Hybrid used only the tree."
                )

    assert prefixes[0] == prefixes[1], "A future video edit changed the learned prefix."
    print(
        f"Verified {len(prefixes[0][0])} identical full-HD learned centers through a chunk boundary."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "exporter", type=Path, help="Compiled Tests/ExportBallDetections.swift binary"
    )
    parser.add_argument("--ranker", type=Path, help="Optional private learned appearance model")
    parser.add_argument(
        "--full-hd-causality-movie",
        type=Path,
        help="Use a local development broadcast to test the learned full-HD path.",
    )
    parser.add_argument(
        "--heatmap", type=Path, help="Optional private native Core ML image detector"
    )
    args = parser.parse_args()
    if args.heatmap and not args.ranker:
        parser.error("--heatmap requires --ranker")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        results = []
        for changed in (False, True):
            name = "other-ending" if changed else "continued"
            movie = folder / f"{name}.mp4"
            truth = render(movie, changed)
            options = ["--ranker", args.ranker.resolve()] if args.ranker else []
            if args.heatmap:
                options += ["--heatmap", args.heatmap.resolve()]
            subprocess.run([args.exporter.resolve(), movie, folder, *options], check=True)
            result = json.loads((folder / f"{name}.detections.json").read_text())
            if args.heatmap:
                subprocess.run([args.exporter.resolve(), movie, folder], check=True)
                fallback = json.loads(movie.with_suffix(".detections.json").read_text())
                assert all(
                    result[k] == fallback[k] for k in ("observations", "cuts", "trackStarts")
                ), "The small movie should reuse the original scanner for every decision."
            rows = {
                round(r["t"] * FPS): (r["x"] * WIDTH, r["y"] * HEIGHT)
                for r in result["observations"]
            }
            cuts = {round(t * FPS) for t in result["cuts"]}
            starts = {round(t * FPS) for t in result["trackStarts"]}
            assert CUT in cuts, "Hard cut in the playing surface went undetected."
            assert all(
                i in truth and np.linalg.norm(np.array(p) - truth[i]) < 3 for i, p in rows.items()
            )
            assert len(set(rows) & set(range(8, 80))) >= 55, "The moving unmarked ball was missed."
            assert any(CUT < i < FUTURE for i in starts), "New track was joined across the cut."
            if not changed:
                assert all(i in rows for i in range(148, 154)), (
                    "Five-second reader boundary interrupted a visible ball."
                )
            results.append(
                (
                    {i: p for i, p in rows.items() if i < FUTURE},
                    {i for i in cuts if i < FUTURE},
                    {i for i in starts if i < FUTURE},
                )
            )
        assert results[0] == results[1], "Changing only future frames altered earlier evidence."
        print(
            "Verified real pixel centers, camera cut and track reset, five-second chunk warmup, and future blindness."
        )
        if args.full_hd_causality_movie:
            if not args.ranker:
                parser.error("--full-hd-causality-movie requires --ranker")
            check_broadcast_prefix(
                args.exporter.resolve(),
                args.ranker,
                args.full_hd_causality_movie,
                folder,
                args.heatmap,
            )


if __name__ == "__main__":
    main()
