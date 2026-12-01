# Stream RGB frames to Apple's local Vision model for same-frame 2D and estimated 3D joints.

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np

BONES = (
    ("head", "neck"),
    ("neck", "root"),
    ("neck", "left_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("neck", "right_shoulder"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("root", "left_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("root", "right_hip"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
)


class VisionPose:
    """One worker per playback. Estimates do not depend on earlier or later frames."""

    def __enter__(self):
        swift = shutil.which("swift")
        if sys.platform != "darwin" or swift is None:
            raise RuntimeError("Player poses require macOS and the Swift command line tools.")
        self._errors = TemporaryFile()
        try:
            self._worker = subprocess.Popen(
                [swift, str(Path(__file__).with_suffix(".swift"))],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._errors,
            )
        except BaseException:
            self._errors.close()
            raise
        return self

    def __exit__(self, *_):
        try:
            with suppress(BrokenPipeError):
                self._worker.stdin.close()
            self._worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._worker.kill()
            self._worker.wait()
        finally:
            self._worker.stdout.close()
            self._errors.close()

    def detect(self, frame: np.ndarray) -> list[dict]:
        """Return visible 2D joints [pixel x, pixel y, confidence] and optional 3D joints."""
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("Vision expects an RGB uint8 frame with shape (height, width, 3).")
        height, width = frame.shape[:2]
        try:
            self._worker.stdin.write(struct.pack(">II", width, height))
            self._worker.stdin.write(memoryview(np.ascontiguousarray(frame)).cast("B"))
            self._worker.stdin.flush()
            response = self._worker.stdout.readline()
        except BrokenPipeError:
            response = b""
        if not response:
            self._errors.seek(0)
            detail = self._errors.read().decode(errors="replace").strip().splitlines()
            reason = next((line for line in detail if "error:" in line.lower()), None)
            reason = reason or next(iter(detail), "worker exited")
            raise RuntimeError(f"macOS Vision could not process the frame. {reason}")
        return json.loads(response)
