# Prove camera resets, source clocks, separate player inputs, and paired scoring in the three-second study.
import copy

import numpy as np

from rogernet.data.dense_openings import Movie
from rogernet.data.player_ball_context import BALL_CHANNELS, features, observed
from rogernet.experiments.player_ball_context import apply, metrics, select, train_indices


def fixture():
    t = np.arange(181) / 30
    xy = np.c_[0.2 + t / 15, 0.3 + t / 20]
    m = Movie(
        "match1_000",
        "match1",
        t,
        xy,
        np.array([0]),
        np.array([0]),
        np.array([]),
        t,
        xy.copy(),
        6.01,
    )
    rows = [
        {
            "t": i / 5,
            "near": {"x": 0.4 + i / 150, "y": 0.8},
            "far": {"x": 0.6 - i / 130, "y": 0.25},
            "nearPose": {"joints": ["leftWrist", {"x": 0.3, "y": 0.6}]},
        }
        for i in range(30)
    ]
    native = [[(i + j) / 30, (i + j) / 40] for i, j in zip(range(7), range(7), strict=True)]
    r = {
        "issues": [{"tick": 24, "xy": native}, {"tick": 25, "xy": native}],
        "playerCuts": [],
        "players": rows,
    }
    return m, r


def test_future_poison_is_invisible_but_real_player_matters():
    m, r = fixture()
    _, x, p, s = features(m, r)
    assert x.shape == (2, 15, 56) and s.all()
    np.testing.assert_allclose(p[0], r["issues"][0]["xy"][4])
    altered = copy.deepcopy(m)
    altered.xy[m.times > 2] = 0.99
    future = copy.deepcopy(r)
    for k in future["players"]:
        if k["t"] > 2:
            k.update(near={"x": 0, "y": 1}, far={"x": 1, "y": 0}, nearPose={})
    assert np.array_equal(features(altered, future)[1][0], x[0])
    without = copy.deepcopy(r)
    without["players"] = []
    _, xx, _, ss = features(m, without)
    np.testing.assert_equal(xx[:, :, :BALL_CHANNELS], x[:, :, :BALL_CHANNELS])
    assert not ss.any() and not xx[:, :, BALL_CHANNELS:].any()
    assert np.any(x[:, :, BALL_CHANNELS:])


def test_visibility_age_and_resets_are_independent():
    m, r = fixture()
    m.starts = np.array([1.98])
    r["playerCuts"] = [1.99]
    _, x, _, _ = features(m, r)
    # The preceding camera history cannot appear in tokens after a restart.
    assert not x[0, :-1, 2].any()
    assert not x[0, :-1, BALL_CHANNELS:].any()
    assert x[0, -1, 2] == 1 and x[0, -1, BALL_CHANNELS + 2] == 1
    q = np.array([0.19, 0.2, 0.5])
    z, ok, _ = observed(np.array([0.2]), np.array([[0.3, 0.4]]), q, np.zeros_like(q), 0.21)
    np.testing.assert_equal(ok, [False, True, False])
    np.testing.assert_equal(z[~ok], 0)


def test_fixed_selection_scoring_and_no_revision_across_camera_reset():
    n = 120
    d = {
        "tick": np.arange(n),
        "movie": np.repeat(["a", "b"], [100, 20]),
        "group": np.repeat(["g", "h"], [100, 20]),
        "track": np.r_[np.zeros(80), np.ones(40)],
        "old": np.zeros((n, 2)),
        "x": np.zeros((n, 1, 1)),
        "y": np.ones((n, 2)),
        "sides": np.ones((n, 2), bool),
    }
    d["y"][5] = np.nan
    ix = train_indices(d)
    assert len(ix) == 100 and 5 not in ix and len(set(ix)) == 100
    models = {
        "ball": {"Transformer": np.full((n, 2), 0.65), "Extra Trees": np.full((n, 2), 0.5)},
        "players": {"Transformer": np.ones((n, 2)), "Extra Trees": np.full((n, 2), 0.4)},
    }
    chosen = select(d, models)
    assert chosen["players"]["best"] == "Transformer"
    p = apply(d, models, chosen)
    m = metrics(d, p)
    assert m["consecutive_pairs"] == 117 and m["direct_targets"] == 119 and m["pass"]
    assert m["scores"]["With players"]["strict_hits"] == 119
    assert metrics(d, p, {"h"})["direct_targets"] == 20
