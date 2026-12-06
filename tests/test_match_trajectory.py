# Check timed donor tracks, exclusions, and alignment to the live ball at the forecast cutoff.
from types import SimpleNamespace

import numpy as np

from rogernet.match_view.trajectory import LEADS, TrajectoryModel, _clip_examples


def observed_clip():
    t = np.arange(0, 4.05, 0.05)
    ball = np.column_stack([0.35 + 0.02 * t, 0.45 - 0.26 * np.cos(np.pi * t)])
    return SimpleNamespace(
        times_s=t,
        label_frames=np.arange(len(t)),
        label_xy=ball * [200, 100],
        width=200,
        height=100,
        clip_id="train2_000",
        cuts_s=np.array([]),
    )


def test_timed_track_uses_other_match_and_ignores_unseen_query_labels(tmp_path):
    clip = observed_clip()
    examples = list(_clip_examples(clip))
    assert examples
    feature, offsets, turn, name, when = examples[0]
    f = tmp_path / "tracks.npz"
    np.savez_compressed(
        f,
        features=[feature, feature],
        paths=[offsets, offsets],
        turns=[turn, turn],
        clips=["heldout_001", name],
        times=[when, when],
    )
    model = TrajectoryModel(f, "heldout")
    i = np.searchsorted(clip.times_s, when)
    samples = np.column_stack([clip.times_s, clip.label_xy / [200, 100]])
    ball = samples[i, 1:]
    first = model.predict(when, samples[: i + 1], ball, None)
    model.reset()
    samples[i + 1 :, 1:] = 0.05
    second = model.predict(when, samples, ball, None)
    assert first.source_clip == second.source_clip == name
    np.testing.assert_array_equal(first.xy, second.xy)
    np.testing.assert_allclose(first.xy[0], ball)
    np.testing.assert_allclose(LEADS[[0, 20, 40]], [0, 1, 2])
    y = first.xy[:, 1]
    assert y[first.turn_index] > max(y[0], y[-1]) + 0.075


def test_historical_targets_do_not_bridge_camera_cuts_or_invisible_labels():
    clip = observed_clip()
    clip.cuts_s = np.array([1.9, 3.5])
    assert not list(_clip_examples(clip))
    clip.cuts_s = np.array([])
    clip.label_xy[20:60, :] = np.nan
    assert not list(_clip_examples(clip))
