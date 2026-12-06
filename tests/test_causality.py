# ------------------------------------------------------------
# test_causality.py — the future must never leak into the inputs.
#
#   * changing FUTURE samples cannot change any prefix (input) value
#   * changing a PAST sample does change the prefix (the test can fail)
#   * a missing detection is NaN + mask=False, never a (0,0,0) position
#   * splits share no trajectory, and windows only come from their split
#   * normalisation depends on training windows only
# ------------------------------------------------------------

import numpy as np

from rogernet.data.splits import split_ids
from rogernet.data.synthetic import REGIMES, SensorModel, observe, simulate
from rogernet.data.windows import WindowSpec, make_windows
from rogernet.models.features import Normalizer, to_tensors
from rogernet.physics import BallParams

FPS = 50.0


def test_image_position_reads_only_the_last_visible_prefix_mark():
    from dataclasses import replace

    from rogernet.models.features import prefix_tensors

    w = {"prefix_obs": np.array([[[20., 40.], [50., 75.], [900., 900.]]]),
         "prefix_mask": np.array([[True, True, False]]),
         "prefix_t": np.array([[-0.8, -0.3, 0.]])}
    norm = Normalizer([20., 10.], [15., 25.], 1., image_size_px=[200, 100])
    observed = prefix_tensors(w, norm)["x"].numpy()
    masked = prefix_tensors(w, replace(norm, mask_image_position=True))["x"].numpy()
    np.testing.assert_allclose(observed[0, :, 2:4], [[-0.5, 0.5], [-0.5, 0.5], [0, 0]])
    np.testing.assert_equal(masked[0, :, 2:4], 0)
    np.testing.assert_array_equal(observed[..., [0, 1, 4, 5]], masked[..., [0, 1, 4, 5]])


def _data(seed=0, n=40):
    rng = np.random.default_rng(seed)
    ts = simulate(n, REGIMES["groundstroke"], BallParams(), rng, min_duration_s=1.0)
    obs, mask = observe(ts, SensorModel(), rng)
    return ts, obs, mask, rng


def _win(ts, obs, mask, keep=None):
    return make_windows(ts.pos, ts.vel, obs, mask, ts.length, ts.ids, FPS, WindowSpec(), keep_ids=keep)


def test_future_changes_do_not_touch_inputs():
    ts, obs, mask, _ = _data()
    w1 = _win(ts, obs, mask)
    obs2 = obs.copy()
    spec = WindowSpec()
    _P, _H, _ = spec.steps(FPS)
    # scramble everything AFTER each window's cutoff, per window, and rebuild
    for k in range(len(w1["traj_id"])):
        n = int(np.where(ts.ids == w1["traj_id"][k])[0][0])
        c = int(w1["cut_index"][k])
        o = obs.copy()
        o[n, c + 1:] = 999.0
        w2 = make_windows(ts.pos, ts.vel, o, mask, ts.length, ts.ids, FPS, spec)
        j = np.where((w2["traj_id"] == w1["traj_id"][k]) & (w2["cut_index"] == c))[0][0]
        np.testing.assert_array_equal(np.nan_to_num(w2["prefix_obs"][j]), np.nan_to_num(w1["prefix_obs"][k]))
        if k > 15:
            break
    # sanity: changing the sample AT the cutoff does change the input
    k = 0
    n = int(np.where(ts.ids == w1["traj_id"][k])[0][0])
    obs2[n, int(w1["cut_index"][k])] += 1.0
    mask2 = mask.copy()
    mask2[n, int(w1["cut_index"][k])] = True
    w3 = make_windows(ts.pos, ts.vel, obs2, mask2, ts.length, ts.ids, FPS, spec)
    assert not np.allclose(np.nan_to_num(w3["prefix_obs"][0]), np.nan_to_num(w1["prefix_obs"][0]))


def test_prefix_times_are_past_and_targets_future():
    ts, obs, mask, _ = _data()
    w = _win(ts, obs, mask)
    assert (w["prefix_t"] <= 0).all() and (w["future_t"] > 0).all()


def test_missing_is_never_zero_position():
    ts, obs, mask, _ = _data()
    w = _win(ts, obs, mask)
    missing = ~w["prefix_mask"]
    assert missing.any()
    assert np.isnan(w["prefix_obs"][missing]).all()
    t = to_tensors(w, Normalizer.fit(w, 0.4))
    x = t["x"].numpy()
    assert (x[..., 3][missing] == 0).all()          # 'visible' flag says missing
    assert (x[..., 3][~missing] == 1).all()


def test_splits_are_disjoint_and_windows_respect_them():
    ts, obs, mask, rng = _data(n=60)
    sp = split_ids(ts.ids, rng)
    wtr, wte = _win(ts, obs, mask, sp["train"]), _win(ts, obs, mask, sp["test"])
    assert set(wtr["traj_id"]).isdisjoint(set(wte["traj_id"]))
    assert set(wte["traj_id"]) <= set(sp["test"])


def test_normalizer_ignores_validation_data():
    ts, obs, mask, rng = _data(n=60)
    sp = split_ids(ts.ids, rng)
    wtr = _win(ts, obs, mask, sp["train"])
    a = Normalizer.fit(wtr, 0.4)
    obs_b = obs.copy()
    val_rows = np.isin(ts.ids, sp["val"])
    obs_b[val_rows] *= 3.0                           # wildly change validation flights
    b = Normalizer.fit(_win(ts, obs_b, mask, sp["train"]), 0.4)
    assert a.as_dict() == b.as_dict()


def test_racket_features_keep_the_ball_tokens_and_mask_missing_keypoints():
    future = np.array([[[13.0, 12.0]]])
    windows = {
        "prefix_obs": np.array([[[8.0, 4.0], [np.nan, np.nan], [10.0, 6.0]]]),
        "prefix_mask": np.array([[True, False, True]]),
        "prefix_t": np.array([[-0.6, -0.3, 0.0]]),
        "prefix_racket": np.array([[[[8.0, 4.0], [999.0, 999.0]],
                                    [[999.0, 999.0], [999.0, 999.0]],
                                    [[10.0, 10.0], [np.nan, np.nan]]]]),
        "prefix_racket_mask": np.array([[[True, False], [True, True], [True, False]]]),
        "future_obs": future,
        "future_true": future,
        "future_mask": np.ones((1, 1), dtype=bool),
    }
    ball_norm = Normalizer.fit(windows, 1.0)
    norm = Normalizer.fit(windows, 1.0, include_racket=True)
    assert "racket_scale" not in ball_norm.as_dict()
    np.testing.assert_allclose(norm.racket_scale, [1.0, 3.0])

    ball = to_tensors(windows, ball_norm)
    combined = to_tensors(windows, Normalizer(**norm.as_dict()))
    np.testing.assert_array_equal(combined["x"][..., :4], ball["x"])
    np.testing.assert_array_equal(combined["mask"], ball["mask"])
    np.testing.assert_array_equal(combined["y"], ball["y"])
    np.testing.assert_allclose(combined["x"][0, :, 4:], [
        [-2.0, -2.0 / 3.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 4.0 / 3.0, 1.0, 0.0, 0.0, 0.0],
    ])
