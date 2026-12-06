# Check cold camera boundaries, real-position inputs, matched targets and decisions on individual leads.
import numpy as np
import pytest

from rogernet.experiments.cold_endpoints import corrected, eligible, features
from rogernet.experiments.cold_start import SCALE, choose, prefix, simple, targets


def test_prefix_ignores_future_pre_cut_and_hidden_ball_and_preserves_elapsed_time():
    t = np.array([0.0, 0.2, 0.32, 0.4, 0.44, 0.5, 0.61, 0.63])
    xy = np.arange(len(t) * 2, dtype=float).reshape(-1, 2)
    xy[3] = np.nan
    rows = prefix(t, xy, start=0.2, at=0.61)
    idx = [1, 2, 4, 6]
    assert rows is not None
    np.testing.assert_allclose(rows[-4:, :2], xy[idx] / SCALE)
    np.testing.assert_allclose(rows[-4:, 3], t[idx] - 0.61, atol=1e-7)
    assert np.all(rows[:-4, 2] == 0) and np.all(rows[:-4, 3] == -1)
    spoof = xy.copy()
    spoof[[0, -1]] = [9999, -1234]
    np.testing.assert_array_equal(prefix(t, spoof, 0.2, 0.61), rows)
    assert prefix(t, xy, 0.50, 0.61) is None
    assert prefix(t, xy, 0.2, 0.74) is None


def test_scoring_can_never_reach_across_a_camera_cut_or_impute_missing_labels():
    t = np.array([0.4, 0.58, 0.90, 0.91, 1.00])
    xy = np.array([[1, 1], [2, 2], [np.nan, np.nan], [8, 8], [4, 4]])
    y = targets(t, xy, end=0.9, at=0.4)
    np.testing.assert_equal(y[0], [2, 2])
    assert np.isnan(y[1:]).all()
    y2 = targets(t, xy, end=1.0, at=0.4)
    np.testing.assert_equal(y2[1], [8, 8])


def test_velocity_baseline_accounts_for_age_since_last_mark():
    x = np.zeros((1, 8, 4), dtype="f4")
    x[0, -2:] = [[0.2, 0.1, 1, -0.3], [0.4, 0.3, 1, -0.1]]
    d = {"x": x}
    got = simple(d, None)
    np.testing.assert_allclose(got["velocity"][0, 1] / SCALE, [1, 0.9], atol=1e-6)


def test_rejected_three_second_correction_cannot_be_confirmed_using_a_different_baseline():
    r = {
        "px": {
            "native": 220,
            "corrected": 217,
            "hold": 362,
            "velocity": 1748,
            "training_mean": 238,
        },
        "groups": 38,
        "targets": 48,
    }
    assert not eligible(r, "corrected")
    assert eligible(r, "native")
    r["targets"] = 29
    assert not eligible(r, "native")
    scores = {
        k: np.repeat(v, 7)
        for k, v in {
            "tuned": 198,
            "native": 200,
            "hold": 210,
            "velocity": 500,
            "training_mean": 210,
        }.items()
    }
    assert choose({"groups_per_horizon": [20] * 7, "visible": [35] * 7, "mean_px": scores}) is None


def test_only_three_second_output_may_change_and_features_require_visible_history():
    x = np.zeros((1, 8, 4), dtype="f4")
    x[:, -3:] = [[0.2, 0.2, 1, -0.4], [0.3, 0.3, 1, -0.2], [0.4, 0.4, 1, 0]]
    age = np.array([0.6])
    width = features(x, age).shape[1]
    fit = {"mean": [0] * width, "spread": [1] * width, "coef": np.eye(width + 1, 2).tolist()}
    old = np.zeros((1, 7, 2), dtype="f4")
    result = corrected({"x": x, "age": age}, old, fit)
    assert result[0, 4, 0] != 0
    assert np.all(result[:, [0, 1, 2, 3, 5, 6]] == 0) and np.all(old == 0)
    x[0, -2, 2] = 0
    with pytest.raises(ValueError):
        features(x, age)
