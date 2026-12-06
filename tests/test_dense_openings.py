# Protect short-history causality, direct target matching and coverage accounting.
import numpy as np

from rogernet.data.dense_openings import Movie, installed, measured_prefix, truths, windows


def movie():
    t = np.arange(111) / 25
    xy = np.c_[0.1 + t / 10, 0.3 + t / 12]
    return Movie(
        "match1_000",
        "match1",
        t,
        xy,
        np.array([0, 1.8]),
        np.array([0.0, 2.4]),
        np.array([2.4]),
        t,
        xy.copy(),
        4.44,
    )


def test_raw_inputs_ignore_future_and_require_several_real_marks():
    m = movie()
    now = 0.12
    d = measured_prefix(m.times, m.xy, now)
    poison = m.xy.copy()
    poison[m.times > now] = 0.99
    e = measured_prefix(m.times, poison, now)
    for a, b in zip(d, e, strict=True):
        np.testing.assert_equal(a, b)
    np.testing.assert_allclose(d[2], m.xy[3])
    assert sum(d[0][:, 4]) == 4
    assert not d[0][d[0][:, 4] == 0].any()
    assert measured_prefix(m.times[:2], m.xy[:2], 0.04) is None
    assert measured_prefix(m.times[:4], m.xy[:4], 0.21) is None
    assert measured_prefix(np.array([0, 0.03, 0.06, 0.20]), m.xy[:4], 0.2) is None


def test_labels_nearest_visible_and_no_target_over_cut():
    m = movie()
    m.labels_t = np.array([0.271, 0.29, 0.302, 0.313, 0.599, 1.0, 3.10])
    m.labels_xy = np.array(
        [
            [0.3, 0.1],
            [np.nan, np.nan],
            [np.nan, np.nan],
            [0.4, 0.2],
            [0.5, 0.7],
            [0.7, 0.3],
            [0.8, 0.4],
        ]
    )
    target = truths(m, 0.1)
    np.testing.assert_allclose(target[:2], [[0.4, 0.2], [0.5, 0.7]])
    assert np.isnan(target[2]).all()
    assert np.isnan(truths(m, 4.3)).all()


def test_old_long_and_half_coverage_and_real_track_reset():
    m = movie()
    assert not installed(m.times[:5], m.xy[:5], 0.16, 0).any()
    np.testing.assert_equal(installed(m.times[:10], m.xy[:10], 0.36, 0), [False, True, False])
    np.testing.assert_equal(installed(m.times[:31], m.xy[:31], 1.2, 0), [True] * 3)
    ex, schedule = windows(m)
    train, _ = windows(m, train=True)
    assert len(train) > len(ex)
    # One raw point since reset, regardless of the discarded older motion.
    assert not schedule[22][-1] and not any(schedule[22][7:10])
    assert schedule[23][-1] and not any(schedule[23][7:10])
    assert not any(schedule[29][7:10]) and not schedule[29][-1]
    assert all(not e[-2].all() for e in ex)
