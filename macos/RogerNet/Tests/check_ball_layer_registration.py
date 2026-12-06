# Verify where the rendered ring actually appears in a private screenshot of the playing match.
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import correlate

from rogernet.video.probe import frame_times


def video_rect(screen):
    """Find the action between the black letterbox bars of the 1190-point QA window."""
    h, w = screen.shape[:2]
    band = np.median(screen[:, int(0.30 * w) : int(0.76 * w)].max(-1), axis=1)
    top = next(
        y for y in range(int(0.10 * h), int(0.40 * h)) if band[y] > 45 and band[y - 7 : y].max() < 5
    )
    bottom = next(
        y for y in range(int(0.50 * h), int(0.82 * h)) if band[y] < 5 and band[y - 5 : y].min() > 45
    )
    black = np.median(screen[top - 15 : top - 5].max(-1), axis=0) < 5
    spans = np.flatnonzero(np.diff(np.r_[False, black, False])).reshape(-1, 2)
    left, right = next((int(l), int(r)) for l, r in spans if l < w / 2 < r)
    return left, top, right, bottom


def match_movie(movie, screen, nominal_start, nominal_end):
    times = frame_times(movie)
    lo = max(0, int(np.searchsorted(times, nominal_start)) - 5)
    hi = min(len(times) - 1, int(np.searchsorted(times, nominal_end)) + 5)
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(movie),
        "-vf",
        f"select=between(n\\,{lo}\\,{hi}),scale=356:200:flags=area",
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    frames = (
        np.frombuffer(subprocess.check_output(command), np.uint8).reshape(-1, 200, 356, 3).mean(-1)
    )
    capture = np.array(Image.fromarray(screen).resize((356, 200), Image.Resampling.BOX)).mean(-1)
    # Static stands look almost identical between source frames. Rank on changing pixels.
    motion = np.ptp(frames, axis=0) > 20
    if motion.sum() < 100:
        raise ValueError("Too few moving pixels to identify the source frame")
    residuals = []
    for frame in frames:
        x, y = frame[motion], capture[motion]
        gain, shift = np.polyfit(x, y, 1)
        residuals.append(float(np.median(np.abs(gain * x + shift - y))))
    index = lo + int(np.argmin(residuals))
    return index, float(times[index]), sorted(residuals)[:2]


def find_ring(gray, center):
    # The installed Retina window's circle has a bright inner stroke and dark border.
    # Search a 121-pixel square. Its center comes from the source movie, never from the layer.
    y, x = np.mgrid[-14:15, -14:15]
    radius = np.hypot(x, y)
    kernel = np.where((radius > 6.9) & (radius < 9.9), 1.0, 0.0)
    dark = ((radius > 4.9) & (radius < 6.6)) | ((radius > 10.25) & (radius < 11.8))
    kernel[dark] = -kernel.sum() / dark.sum()
    cx, cy = np.rint(center).astype(int)
    left, right = max(0, cx - 60), min(gray.shape[1], cx + 61)
    top, bottom = max(0, cy - 60), min(gray.shape[0], cy + 61)
    response = correlate(gray[top:bottom, left:right], kernel, mode="nearest") / np.sum(
        kernel[kernel > 0]
    )
    response[:14, :] = response[-14:, :] = -np.inf
    response[:, :14] = response[:, -14:] = -np.inf
    dy, dx = np.unravel_index(response.argmax(), response.shape)
    return [int(left + dx), int(top + dy)], float(response[dy, dx])


def compare(capture, traces, movies, raw):
    meta = json.loads(Path(str(capture) + ".json").read_text())
    movie = movies / (meta["movie"] + ".mp4")
    trace = json.loads((traces / (movie.stem + ".json")).read_text())
    events = [
        p
        for p in trace["dedicatedBallPaints"]
        if meta["captureStartHost"] - 0.15 < p["host"] < meta["captureEndHost"] + 0.15
    ]
    if not events:
        raise ValueError("No overlapping capture and playback events")
    screen = np.array(Image.open(capture).convert("RGB"))
    left, top, right, bottom = video_rect(screen)
    region = screen[top:bottom, left:right]
    index, t, residuals = match_movie(
        movie, region, events[0]["displayedPTS"], events[-1]["displayedPTS"]
    )
    observations = json.loads((raw / (movie.stem + ".detections.json")).read_text())["observations"]
    source = min(observations, key=lambda p: abs(p["t"] - t))
    if abs(source["t"] - t) > 1e-6:
        raise ValueError("No exact original detector center on the identified video frame")
    expected = np.array([source["x"] * region.shape[1], source["y"] * region.shape[0]])
    reflected = np.array([expected[0], region.shape[0] - expected[1]])
    ring, response = find_ring(region.mean(-1), expected)
    _, other = find_ring(region.mean(-1), reflected)
    return {
        "movie": movie.stem,
        "source_frame": index,
        "source_time": t,
        "source_runnerup_residuals": residuals,
        "video_rect_device_px": [left, top, right, bottom],
        "expected_ring_in_video_rect": expected.round(2).tolist(),
        "observed_ring_in_video_rect": ring,
        "ring_registration_error_px": float(np.linalg.norm(ring - expected)),
        "ring_score": response,
        "mirror_window_ring_score": other,
        "mirror_y_separation_px": float(abs(expected[1] - reflected[1])),
        "screen_capture_sha256": hashlib.sha256(capture.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("movies", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("captures", type=Path, nargs="+")
    args = parser.parse_args()
    print(
        json.dumps(
            [compare(p, args.traces, args.movies, args.raw) for p in args.captures], indent=2
        )
    )
