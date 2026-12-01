# Verify frame identity, completeness and invalidation of replayed player poses.

import json
from dataclasses import replace

import numpy as np
import pytest

from rogernet.data.racketvision import RacketVisionClip
from rogernet.match_view import cache
from rogernet.match_view.source import MatchFrame


@pytest.fixture
def scene(tmp_path, monkeypatch):
    clip = RacketVisionClip(
        "match1_000",
        tmp_path / "clip.mp4",
        2,
        2,
        "revision",
        "video-hash",
        np.array([0.0, 0.08]),
        np.array([]),
        np.array([]),
        np.empty((0, 2)),
    )
    frames = [
        MatchFrame(i, t, np.full((2, 2, 3), i, np.uint8), None, False, i == 0)
        for i, t in enumerate(clip.times_s)
    ]
    calls = []

    class Detector:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def detect(self, rgb):
            value = int(rgb[0, 0, 0])
            calls.append(value)
            return [{"joints": {"root": [value, value, 0.9]}, "joints3d": {}}]

    monkeypatch.setattr(cache, "VisionPose", Detector)
    monkeypatch.setattr(cache, "outputs_root", lambda: tmp_path)
    return clip, frames, calls, tmp_path / "match_view/cache/match1_000.json"


def test_exact_frame_replay_and_identity_invalidation(scene, monkeypatch):
    clip, (first, second), calls, path = scene
    with cache.open_poses(clip) as poses:
        assert not poses.cached
        expected = [poses.detect(first), poses.detect(second)]
    assert calls == [0, 1] and path.is_file()
    with cache.open_poses(clip) as poses:
        assert poses.cached
        assert poses.detect(first) == expected[0]
        assert poses.detect(second) == expected[1]
    assert calls == [0, 1]
    with cache.open_poses(replace(clip, sha256="different video")) as poses:
        assert not poses.cached
    monkeypatch.setattr(cache.platform, "mac_ver", lambda: ("different OS", (), ""))
    with cache.open_poses(clip) as poses:
        assert not poses.cached
    with cache.open_poses(clip) as poses:
        assert not poses.cached
        poses.detect(first)
        poses.detect(second)
    assert json.loads(path.read_text())["identity"]["os"][2] == "different OS"


def test_incomplete_or_failed_run_never_publishes_misaligned_rows(scene):
    clip, (first, second), _, path = scene
    with cache.open_poses(clip) as poses:
        poses.detect(second)
    assert not path.exists()
    with pytest.raises(ValueError, match="presentation order"), cache.open_poses(clip) as poses:
        poses.detect(first)
        poses.detect(first)
    assert not path.exists()
    with pytest.raises(RuntimeError, match="stopped"), cache.open_poses(clip) as poses:
        poses.detect(first)
        poses.detect(second)
        raise RuntimeError("stopped")
    assert not path.exists()


def test_broken_cache_is_replaced_after_a_successful_run(scene):
    clip, frames, _, path = scene
    path.parent.mkdir(parents=True)
    path.write_text('{"identity":')
    with cache.open_poses(clip) as poses:
        assert not poses.cached
        for frame in frames:
            poses.detect(frame)
    record = json.loads(path.read_text())
    record["frames"][0][0]["joints"]["root"] = "invalid"
    path.write_text(json.dumps(record))
    with cache.open_poses(clip) as poses:
        assert not poses.cached
