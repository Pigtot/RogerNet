# ------------------------------------------------------------
# probe.py — inspect a video file with FFmpeg's tools.
#
# Tennis example: a "60 fps" clip should have a new picture every
# 1/60 s ≈ 16.7 ms. If some gaps are 33 ms (a dropped frame) or 0 ms
# (a duplicated timestamp), physics would see the ball "teleport" or
# "freeze". So we read every frame's TRUE presentation time (PTS =
# when the frame should be shown, in seconds) and summarise the gaps.
#
# Words:
#   nominal fps (r_frame_rate)  = the rate the container claims
#   average fps (avg_frame_rate)= frames / duration
#   VFR (variable frame rate)   = gaps between frames are not all equal
# ------------------------------------------------------------

from __future__ import annotations

import json
import re
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def _rate(s: str | None) -> float | None:
    try:
        f = Fraction(s)  # e.g. "30000/1001"
        return float(f) if f else None
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def frame_times(path: Path) -> np.ndarray:
    """Sorted presentation timestamps (seconds) of all video packets, no decoding needed."""
    r = _run(["ffprobe", "-v", "error", "-select_streams", "v:0",
              "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(path)])
    vals = [float(x) for x in r.stdout.split() if x and x != "N/A"]
    return np.sort(np.asarray(vals, dtype=np.float64))


def timing_stats(t: np.ndarray, nominal_fps: float | None) -> dict[str, Any]:
    """Summarise frame-to-frame gaps. Pure function (unit-tested)."""
    if len(t) < 2:
        return {"n_timestamps": len(t), "vfr": None}
    dt = np.diff(t)
    med = float(np.median(dt))
    dup = int(np.sum(dt <= 1e-9))
    # a gap that is off by more than 25% of the typical gap counts as irregular
    irregular = int(np.sum(np.abs(dt - med) > 0.25 * med)) if med > 0 else len(dt)
    return {
        "n_timestamps": len(t),
        "first_pts_s": float(t[0]),
        "last_pts_s": float(t[-1]),
        "median_dt_s": med,
        "min_dt_s": float(dt.min()),
        "max_dt_s": float(dt.max()),
        "fps_from_median_dt": (1.0 / med) if med > 0 else None,
        "duplicate_timestamps": dup,
        "irregular_gaps": irregular,
        "irregular_fraction": irregular / len(dt),
        # VFR if more than 1% of gaps are irregular
        "vfr": bool(irregular / len(dt) > 0.01),
        "nominal_matches_measured": (
            None if not nominal_fps or med <= 0 else bool(abs(1.0 / med - nominal_fps) / nominal_fps < 0.02)
        ),
    }


def decode_check(path: Path) -> dict[str, Any]:
    """Fully decode the video stream once: count frames and collect decoder errors."""
    r = _run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:v:0",
              "-f", "null", "-progress", "pipe:1", "-"])
    frames = [int(m) for m in re.findall(r"^frame=(\d+)$", r.stdout, flags=re.MULTILINE)]
    errors = [ln for ln in r.stderr.splitlines() if ln.strip()]
    return {"decoded_frames": frames[-1] if frames else 0, "decode_errors": len(errors),
            "decode_error_examples": errors[:5], "decode_ok": r.returncode == 0 and not errors}


def scene_cuts(path: Path, threshold: float = 0.3) -> list[float]:
    """Times (s) where the picture changes abruptly — camera cuts, replays, graphics."""
    r = _run(["ffmpeg", "-v", "info", "-nostdin", "-i", str(path), "-map", "0:v:0",
              "-vf", f"select='gt(scene,{threshold})',showinfo", "-f", "null", "-"])
    return [float(x) for x in re.findall(r"pts_time:([0-9.]+)", r.stderr)]


def probe(path: str | Path, *, decode: bool = True, scenes: bool = False) -> dict[str, Any]:
    path = Path(path)
    r = _run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format",
              "-show_streams", str(path)])
    if r.returncode != 0:
        return {"path": str(path), "opens": False, "error": r.stderr.strip()[:500]}
    meta = json.loads(r.stdout)
    v = next((s for s in meta.get("streams", []) if s.get("codec_type") == "video"), None)
    if v is None:
        return {"path": str(path), "opens": False, "error": "no video stream"}
    nominal = _rate(v.get("r_frame_rate"))
    out: dict[str, Any] = {
        "path": str(path),
        "opens": True,
        "codec": v.get("codec_name"),
        "pix_fmt": v.get("pix_fmt"),
        "width": v.get("width"),
        "height": v.get("height"),
        "nominal_fps": nominal,
        "avg_fps": _rate(v.get("avg_frame_rate")),
        "container_frames": int(v["nb_frames"]) if str(v.get("nb_frames", "")).isdigit() else None,
        "duration_s": float(meta["format"].get("duration", "nan")),
        "bytes": int(meta["format"].get("size", 0)),
        "has_audio": any(s.get("codec_type") == "audio" for s in meta["streams"]),
    }
    out.update(timing_stats(frame_times(path), nominal))
    if decode:
        out.update(decode_check(path))
        out["frame_count_consistent"] = (
            out["decoded_frames"] == out["n_timestamps"]
            and (out["container_frames"] in (None, out["decoded_frames"]))
        )
    if scenes:
        out["scene_cuts_s"] = scene_cuts(path)
    return out
