# ------------------------------------------------------------
# test_video_probe.py — does the probe tell the truth about real files?
#
# We CREATE small videos with FFmpeg whose properties we know exactly
# (frame count, frame rate, a dropped-frame gap) and check the probe
# reports them. This tests behaviour, not a copy of the code.
# ------------------------------------------------------------

import shutil
import subprocess

import numpy as np
import pytest

from rogernet.video import probe as vp
from rogernet.video.frames import read_frames

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _make(path, fps=25, seconds=2, extra_vf=None):
    vf = f"testsrc=size=160x90:rate={fps}:duration={seconds}"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", vf]
    if extra_vf:
        cmd += ["-vf", extra_vf, "-fps_mode", "passthrough"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True)


def test_constant_frame_rate_clip(tmp_path):
    f = tmp_path / "cfr.mp4"
    _make(f, fps=25, seconds=2)
    p = vp.probe(f)
    assert p["opens"] and p["decode_ok"]
    assert p["decoded_frames"] == 50 == p["n_timestamps"]
    assert p["nominal_fps"] == pytest.approx(25)
    assert p["fps_from_median_dt"] == pytest.approx(25, rel=1e-3)
    assert p["vfr"] is False and p["duplicate_timestamps"] == 0
    assert p["frame_count_consistent"]


def test_dropped_frames_are_flagged_as_vfr(tmp_path):
    # keep all frames, but shift timestamps after frame 10 by +5 frame-gaps -> one big hole
    f = tmp_path / "gap.mp4"
    _make(f, fps=25, seconds=2, extra_vf="setpts='if(lt(N,10),N,N+5)/25/TB'")
    p = vp.probe(f)
    assert p["max_dt_s"] == pytest.approx(6 / 25, abs=2e-3)   # the hole is 6 frame-gaps long
    assert p["irregular_gaps"] >= 1


def test_timing_stats_detects_duplicates_and_vfr():
    t = np.arange(100) / 60.0
    t = np.insert(t, 50, t[50])            # a duplicated timestamp
    t[70:] += 0.5                          # a half-second jump
    s = vp.timing_stats(np.sort(t), nominal_fps=60)
    assert s["duplicate_timestamps"] == 1
    assert s["max_dt_s"] > 0.4
    assert s["fps_from_median_dt"] == pytest.approx(60, rel=1e-6)


def test_read_frames_returns_requested_frame(tmp_path):
    f = tmp_path / "cfr.mp4"
    _make(f, fps=25, seconds=1)
    fr = read_frames(f, [0, 12, 24], 160, 90)
    assert sorted(fr) == [0, 12, 24]
    assert fr[12].shape == (90, 160, 3)
    assert not np.array_equal(fr[0], fr[24])   # testsrc changes over time
