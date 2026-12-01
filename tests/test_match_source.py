# Synthetic video with known colors and timestamps exercises the real match playback input.

import json
import shutil
import subprocess
from contextlib import closing

import numpy as np
import pytest

from rogernet.acquisition.inventory import rel, sha256_file
from rogernet.data import racketvision
from rogernet.match_view.source import frames, open_clip
from rogernet.video.probe import probe


@pytest.fixture
def release(tmp_path, monkeypatch):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg is required for match playback")
    root = tmp_path / "tennis"
    for directory in ("info", "videos", "all/match1/csv"):
        (root / directory).mkdir(parents=True)
    (root / "info/metainfo.json").write_text('{"image_shape":[16,32,3]}')
    for split in racketvision.SPLITS:
        (root / f"info/{split}.json").write_text('[["match1","000"]]' if split == "val" else "[]")
    labels = root / "all/match1/csv/000_ball.csv"
    labels.write_text("Frame,Visibility,X,Y\n1,1,2,5\n2,0,0,0\n3,1,6,7\n")
    video = root / "videos/match1_000.mp4"
    pixels = np.arange(4, dtype=np.uint8) * 50
    raw = np.broadcast_to(pixels[:, None, None, None], (4, 16, 32, 3)).tobytes()
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-video_size",
        "32x16",
        "-framerate",
        "10",
        "-i",
        "pipe:0",
        "-vf",
        "setpts='if(lt(N,2),N,N+2)'",
        "-fps_mode",
        "passthrough",
        "-c:v",
        "libx264rgb",
        "-crf",
        "0",
        str(video),
    ]
    subprocess.run(cmd, input=raw, check=True)
    inventory = {
        rel(path): {
            "source_id": racketvision.SOURCE, "revision": "local-test", "sha256": sha256_file(path)
        }
        for path in root.rglob("*")
        if path.is_file()
    }
    record = probe(video)
    # Include scene-detector rounding on a frame timestamp.
    record.update(inventory[rel(video)], scene_cuts_s=[0.400001])
    (tmp_path / "probes.json").write_text(json.dumps({rel(video): record}))
    monkeypatch.setattr(racketvision, "load", lambda: inventory)
    monkeypatch.setattr(racketvision, "sources", lambda: {racketvision.SOURCE: {"local_dir": "."}})
    monkeypatch.setattr(racketvision, "project_root", lambda: tmp_path)
    monkeypatch.setattr(racketvision, "inventory_dir", lambda: tmp_path)
    return labels


def test_pixels_timestamps_and_sparse_labels_stay_on_the_same_frame(release):
    stream = list(frames(open_clip("match1_000")))
    assert [f.index for f in stream] == [0, 1, 2, 3]
    assert [f.time_s for f in stream] == pytest.approx([0, 0.1, 0.4, 0.5])
    assert [f.rgb[0, 0, 0] for f in stream] == [0, 50, 100, 150]
    assert [f.annotated for f in stream] == [False, True, True, True]
    assert [f.ball_xy for f in stream] == [None, (2, 5), None, (6, 7)]
    assert [f.reset for f in stream] == [True, False, True, False]
    with closing(frames(open_clip("match1_000"))) as partial:
        assert next(partial).rgb.shape == (16, 32, 3)


def test_playback_rejects_unknown_or_modified_clip_data(release):
    with pytest.raises(ValueError, match="Unknown clip"):
        open_clip("../match1_000")
    release.write_text("Frame,Visibility,X,Y\n")
    with pytest.raises(ValueError, match="SHA-256"):
        open_clip("match1_000")
