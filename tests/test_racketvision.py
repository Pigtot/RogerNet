# Regression checks for causal prefixes and sparse-label scoring in real video.

import json

import numpy as np

from rogernet.data.racketvision import (
    RacketVisionSpec,
    _clip_windows,
    _manual_ball,
    _manual_rackets,
)


def test_future_annotations_cannot_change_a_prefix_or_create_exact_targets(tmp_path):
    times = np.asarray([0.0, 0.09, 0.19, 0.31, 0.42, 0.49, 0.54, 0.65, 0.7, 0.8])
    labels = tmp_path / "000_ball.csv"
    labels.write_text("Frame,Visibility,X,Y\n1,1,30,40\n2,0,0,0\n3,1,40,50\n5,0,0,0\n6,1,51,61\n")
    frames, xy = _manual_ball(labels, len(times), (1080, 1920))
    spec = RacketVisionSpec(
        prefix_s=0.3, stride_s=0.3, horizons_s=(0.2, 0.4), target_tolerance_s=0.04
    )

    def window(positions):
        return _clip_windows(times, np.array([]), frames, positions, "match10", "000", spec)

    before = window(xy)
    changed = xy.copy()
    changed[frames > 3] = np.nan
    after = window(changed)

    assert before["cut_index"].tolist() == after["cut_index"].tolist() == [3]
    np.testing.assert_allclose(before["prefix_obs"], after["prefix_obs"])
    np.testing.assert_allclose(before["prefix_t"], after["prefix_t"])
    assert before["prefix_mask"][0, -3:].tolist() == [True, False, True]
    assert np.isnan(before["prefix_obs"][0, -2]).all()
    assert before["target_frame"].tolist() == [[6, -1]]
    assert before["future_mask"].tolist() == [[True, False]]
    np.testing.assert_allclose(before["future_t"], [[0.23, np.nan]])
    np.testing.assert_allclose(before["target_offset_s"], [[0.03, np.nan]])
    assert not after["future_mask"].any()


def test_camera_cut_excludes_windows_whose_prefix_or_future_spans_it():
    times = np.arange(21) / 10
    frame = np.arange(len(times))
    xy = np.stack((frame, frame), axis=1).astype(float)
    spec = RacketVisionSpec(
        prefix_s=0.3, horizons_s=(0.2, 0.5), stride_s=0.1, target_tolerance_s=0.0
    )
    windows = _clip_windows(times, np.array([1.0]), frame, xy, "match10", "000", spec)

    assert windows["cut_index"].tolist() == [3, 4, 13, 14, 15]
    assert windows["target_frame"].tolist() == [[5, 8], [6, 9], [15, 18], [16, 19], [17, 20]]
    np.testing.assert_allclose(windows["prefix_obs"][2, -4:, 0], [10, 11, 12, 13])


def test_manual_racket_visibility_comes_from_each_keypoint(tmp_path):
    path = tmp_path / "train_coco.json"
    path.write_text(json.dumps({
        "categories": [{"id": 7, "name": "tennis_racket"}, {"id": 1, "name": "ball"}],
        "images": [{"id": 0, "file_name": "match1/frame/000/0009.jpg", "width": 1920, "height": 1080}],
        "annotations": [
            {"id": 0, "image_id": 0, "category_id": 1},
            {"id": 1, "image_id": 0, "category_id": 7, "num_keypoints": 5,
             "keypoints": [10, 20, 1, 50, 70, 0, 1930, 70, 1, 0, 0, 1, 60, 80, 1]},
        ],
    }))

    by_clip, outside = _manual_rackets(path, [("match1", "000")], (1080, 1920))
    first = by_clip["match1", "000"][9][0]

    assert outside == 1
    np.testing.assert_allclose(first, [[10, 20], [np.nan, np.nan], [np.nan, np.nan], [0, 0], [60, 80]])


def test_rackets_follow_same_frames_without_changing_ball_windows():
    times = np.arange(15) / 10
    frames = np.arange(15)
    balls = np.full((15, 2), 10.0)
    balls[[1, 6]] = np.nan
    cuts = np.array([0.6])
    spec = RacketVisionSpec(prefix_s=0.3, stride_s=1.0, horizons_s=(0.2,), include_racket=True)
    near = np.array([[12.0, 12.0], [np.nan, np.nan], [12.0, 10.0], [11.0, 13.0], [11.0, 9.0]])
    far = near + 50
    rackets = {1: [far, near], 4: [far], 6: [near], 7: [far, near], 10: [far]}

    normal = _clip_windows(times, cuts, frames, balls, "match1", "000", spec)
    with_rackets = _clip_windows(times, cuts, frames, balls, "match1", "000", spec, rackets=rackets)
    changed = {**rackets, 4: [near], 10: [near]}
    with_changed_future = _clip_windows(times, cuts, frames, balls, "match1", "000", spec, rackets=changed)

    for key in normal:
        np.testing.assert_array_equal(with_rackets[key], normal[key])
    assert with_rackets["cut_index"].tolist() == [3, 9]
    np.testing.assert_allclose(with_rackets["prefix_racket"], with_changed_future["prefix_racket"])
    # Frame 1 can use frame 0's ball, but frame 6 cannot use a ball from before the camera cut.
    np.testing.assert_allclose(with_rackets["prefix_racket"][:, -3], [near, near])
    assert not with_rackets["prefix_racket_mask"][1, -4].any()
    assert with_rackets["prefix_racket_mask"][0, -3].tolist() == [True, False, True, True, True]
    np.testing.assert_allclose(with_rackets["prefix_t"][:, -3], [-0.2, -0.2])


def test_selected_splits_never_load_test_ball_labels(monkeypatch):
    from types import SimpleNamespace

    from rogernet.data.racketvision import RacketVisionRelease, load_racketvision

    frames = np.arange(21)
    sample = SimpleNamespace(times_s=frames / 10, cuts_s=np.array([]), label_frames=frames,
                             label_xy=np.column_stack((frames, frames)))
    opened = []

    def read_clip(match, rally):
        assert match != "reserved"
        opened.append((match, rally))
        return sample

    release = SimpleNamespace(image_shape=(1080, 1920), revision="fixture", clip=read_clip,
                              groups={"train": [("first", "000")], "val": [("second", "000")],
                                      "test": [("reserved", "000")]})
    monkeypatch.setattr(RacketVisionRelease, "open", lambda: release)
    data = load_racketvision(splits=("train", "val"))
    assert set(data.windows) == {"train", "val"}
    assert opened == [("first", "000"), ("second", "000")]
