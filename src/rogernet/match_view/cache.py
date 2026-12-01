# Keep same-frame Vision estimates locally so replay can run without pose inference.

from __future__ import annotations

import hashlib
import json
import math
import platform
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from rogernet.config import outputs_root
from rogernet.data.racketvision import RacketVisionClip
from rogernet.match_view.pose import VisionPose
from rogernet.match_view.source import MatchFrame


def _identity(clip: RacketVisionClip) -> dict:
    directory = Path(__file__).parent
    return {
        "schema": 1,
        "clip_id": clip.clip_id,
        "video_sha256": clip.sha256,
        "dataset_revision": clip.revision,
        "shape_hw": [clip.height, clip.width],
        "frames": len(clip.times_s),
        "presentation_times_sha256": hashlib.sha256(
            clip.times_s.astype("<f8").tobytes()
        ).hexdigest(),
        "worker_sha256": {
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ("pose.py", "pose.swift")
        },
        "os": [platform.system(), platform.release(), platform.mac_ver()[0], platform.machine()],
    }


def _valid_joints(joints: object) -> bool:
    return isinstance(joints, dict) and all(
        isinstance(point, list)
        and len(point) == 3
        and all(type(value) in (int, float) and math.isfinite(value) for value in point)
        for point in joints.values()
    )


def _load(path: Path, identity: dict) -> list | None:
    try:
        record = json.loads(path.read_bytes())
        if not isinstance(record, dict) or record.get("identity") != identity:
            return None
        rows = record.get("frames")
        if not isinstance(rows, list) or len(rows) != identity["frames"]:
            return None
        for people in rows:
            if not isinstance(people, list) or not all(
                isinstance(person, dict)
                and _valid_joints(person.get("joints"))
                and _valid_joints(person.get("joints3d"))
                for person in people
            ):
                return None
        return rows
    except (FileNotFoundError, UnicodeError, ValueError, OverflowError):
        return None


def _save(path: Path, identity: dict, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Unique temporary names also allow two viewers of the same clip to finish concurrently.
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(
                {"identity": identity, "frames": rows}, file, separators=(",", ":"), allow_nan=False
            )
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


class PoseFrames:
    """Expose only the requested frame's detections, in playback order."""

    def __init__(self, clip: RacketVisionClip, stack: ExitStack, rows: list | None):
        self.cached = rows is not None
        self._times = clip.times_s
        self._last_index = -1
        self._stack = stack
        self._worker: VisionPose | None = None
        self._rows = rows if self.cached else []

    def detect(self, frame: MatchFrame) -> list[dict]:
        i = frame.index
        if not self._last_index < i < len(self._times) or self._times[i] != frame.time_s:
            raise ValueError(
                "Pose frames must follow this clip's presentation order and timestamps"
            )
        self._last_index = i
        if self.cached:
            return self._rows[i]
        if self._worker is None:
            self._worker = self._stack.enter_context(VisionPose())
        people = self._worker.detect(frame.rgb)
        self._rows.append(people)
        return people


@contextmanager
def open_poses(clip: RacketVisionClip) -> Iterator[PoseFrames]:
    """Run Vision on demand. Publish only a complete, successful pass, indexed from frame zero."""
    path = outputs_root() / "match_view" / "cache" / f"{clip.clip_id}.json"
    identity = _identity(clip)
    with ExitStack() as stack:
        stream = PoseFrames(clip, stack, _load(path, identity))
        yield stream
    if not stream.cached and len(stream._rows) == len(clip.times_s):
        _save(path, identity, stream._rows)
