# ------------------------------------------------------------
# frames.py — read selected or consecutive video frames as NumPy RGB arrays.
#
# We ask FFmpeg for "the frame with index k" (counted in decode order
# from the start), so annotations that say "frame 37" line up with the
# exact picture they were drawn on. Output shape: (height, width, 3), uint8.
# ------------------------------------------------------------

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Generator
from pathlib import Path

import numpy as np


def stream_rgb(path: Path, width: int, height: int) -> Generator[np.ndarray, None, None]:
    """Decode in presentation order. Passthrough preserves frame IDs on uneven timelines."""
    cmd = [
        "ffmpeg", "-v", "error", "-xerror", "-nostdin", "-noautorotate", "-i", str(path),
        "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "pipe:1",
    ]
    frame_bytes = height * width * 3
    # The pipe holds at most a few frames. Keep diagnostics off it so corrupt input cannot
    # mix log text into pixels or block the decoder on an unread error message.
    with (
        tempfile.TemporaryFile() as errors,
        subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors) as process,
    ):
        assert process.stdout is not None
        try:
            while raw := process.stdout.read(frame_bytes):
                if len(raw) != frame_bytes:
                    raise ValueError(f"Incomplete RGB frame from {path}")
                yield np.frombuffer(raw, np.uint8).reshape(height, width, 3)
            if process.wait():
                errors.seek(0)
                raise ValueError(f"Cannot decode {path}: {errors.read(1000).decode(errors='replace')}")
        finally:
            if process.poll() is None:
                process.terminate()


def read_frames(path: str | Path, indices: list[int], width: int, height: int,
                scale_width: int | None = None) -> dict[int, np.ndarray]:
    """Return {frame_index: RGB array}. Optionally downscale to scale_width (keeps aspect)."""
    idx = sorted({int(i) for i in indices})
    if not idx:
        return {}
    sel = "+".join(f"eq(n\\,{i})" for i in idx)
    out_w, out_h = width, height
    vf = f"select='{sel}'"
    if scale_width and scale_width < width:
        out_w = scale_width
        out_h = round(height * scale_width / width / 2) * 2
        vf += f",scale={out_w}:{out_h}"
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:v:0", "-vf", vf,
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frame_bytes = out_w * out_h * 3
    n = len(raw) // frame_bytes
    arr = np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8).reshape(n, out_h, out_w, 3)
    return {i: arr[k] for k, i in enumerate(idx[:n])}
