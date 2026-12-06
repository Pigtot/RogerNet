# Enforce the observation and decision clocks for three-second strike-conditioned inputs.
import numpy as np
import pytest

from rogernet.data.shot_phase import BALL_CHANNELS, PHASE_CHANNELS, STEPS, feature


def test_strike_history_requires_an_available_decision_and_respects_track_resets():
    times = np.arange(151) / 30
    positions = np.column_stack((times / 6, np.sin(times) / 6 + 0.5))
    issue = {"t": 90, "contact": 80, "start": 1.0, "xy": np.full((7, 2), 0.5)}
    hits = [
        {"start": 1.0, "available": 49, "contact": 45},
        {"start": 1.0, "available": 84, "contact": 80},
    ]
    features = feature(times, positions, hits, issue)
    assert features.shape == (STEPS, BALL_CHANNELS + PHASE_CHANNELS)
    # Retroactive contact estimates and coordinates made visible after issue cannot affect its features.
    later = hits + [{"start": 1.0, "available": 91, "contact": 86}]
    poisoned = positions.copy()
    poisoned[times > 3.0] = 900
    np.testing.assert_array_equal(feature(times, poisoned, later, issue), features)
    other_track = [{"start": 0, "available": 20, "contact": 16}, *hits]
    np.testing.assert_array_equal(feature(times, positions, other_track, issue), features)
    without_prior = feature(times, positions, hits[-1:], issue)
    np.testing.assert_array_equal(without_prior[:, :BALL_CHANNELS], features[:, :BALL_CHANNELS])
    assert not np.array_equal(without_prior[:, BALL_CHANNELS:], features[:, BALL_CHANNELS:])
    with pytest.raises(ValueError, match="unavailable strike"):
        feature(times, positions, hits[:1], issue)
