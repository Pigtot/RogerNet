# Check foot-mark scaling, causal velocity fitting and retirement across gaps.
import numpy as np
import pytest

from rogernet.match_view.player_paths import LEAD_S, player_forecast, read_player_marks

HEADER = "frame,near_x_px,near_y_px,far_x_px,far_y_px\n"


def test_player_marks_normalize_each_player_and_keep_explicit_gaps(tmp_path):
    source = tmp_path / "feet.csv"
    source.write_text(HEADER + "1,80,135,,\n3,,,160,45\n5,0,0,16,18\n")
    marks = read_player_marks(source, (320, 180), 6)
    assert set(marks) == {1, 3, 5}
    np.testing.assert_allclose(marks[1][0], [0.25, 0.75])
    assert marks[1][1] is None and marks[3][0] is None
    np.testing.assert_allclose(marks[3][1], [0.5, 0.25])
    np.testing.assert_allclose(marks[5], [[0, 0], [0.05, 0.10]])


@pytest.mark.parametrize("row", ["1,1,,2,2", "2,320,0,,", "8,,,,", "0,,,,\n0,1,1,,"])
def test_invalid_frame_or_incomplete_or_outside_mark_fails(tmp_path, row):
    path = tmp_path / "invalid.csv"
    path.write_text(HEADER + row + "\n")
    with pytest.raises(ValueError):
        read_player_marks(path, (320, 180), 8)


def test_forecast_fits_the_observed_motion_and_advances_smoothly_between_marks():
    times = np.array([0.4, 0.53, 0.74, 1.0])
    velocity = np.array([0.2, -0.1])
    points = np.array([0.25, 0.7]) + times[:, None] * velocity
    history = [(0.0, [0.9, 0.1]), *zip(times, points), (1.6, [0.0, 0.0])]
    path = player_forecast(history, 1.0)
    assert path.shape == (31, 2)
    np.testing.assert_allclose(
        path, points[-1] + 0.5 * (1 - np.exp(-2 * LEAD_S[:, None])) * velocity
    )
    # The old outlier has left the fit; the future outlier cannot affect this issued forecast.
    np.testing.assert_array_equal(path, player_forecast(list(zip(times, points)), 1.0))
    midway = player_forecast(history, 1.1)
    np.testing.assert_allclose(midway[:-3], path[3:])
    # A noisy intermediate mark changes the least-squares fit even with identical endpoints.
    points[1, 0] += 0.03
    fitted_x = np.polyfit(times, points[:, 0], 1)[0]
    noisy_path = player_forecast(zip(times, points, strict=True), 1.0)
    assert noisy_path[-1, 0] == pytest.approx(points[-1, 0] + fitted_x * 0.5 * (1 - np.exp(-2)))


def test_gap_resets_player_history_and_stationary_marks_stay_stationary():
    history = [(0.0, [0.25, 0.5]), (0.15, [0.3, 0.5]), (0.2, None), (0.35, [0.8, 0.5])]
    assert player_forecast(history, 0.2) is None
    assert player_forecast(history, 0.35) is None
    history.append((0.41, [0.8, 0.5]))
    assert player_forecast(history, 0.41) is None
    history.append((0.47, [0.8, 0.5]))
    path = player_forecast(history, 0.72)  # Last visible exactly 0.25 s ago.
    np.testing.assert_allclose(path, np.tile([0.8, 0.5], (31, 1)))
    assert player_forecast(history, 0.721) is None


def test_speed_cap_applies_to_the_whole_velocity_vector():
    history = [(0.0, [0.1, 0.1]), (0.15, [0.7, 0.7])]
    path = player_forecast(history, 0.15)
    distance = np.linalg.norm(path[-1] - path[0])
    assert distance == pytest.approx(0.55 * 0.5 * (1 - np.exp(-2)))
