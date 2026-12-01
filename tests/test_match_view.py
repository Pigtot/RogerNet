# Check current-frame ball tracking, rolling forecasts, and the effect of a camera cut.
from types import SimpleNamespace

import numpy as np

from rogernet.match_view.session import MatchSession
from rogernet.match_view.source import MatchFrame

NEAR = {"joints": {"root": [90, 74, 1]}, "joints3d": {}}
FAR = {"joints": {"root": [110, 25, 1]}, "joints3d": {}}
PEOPLE = [FAR, NEAR]
DARK = np.zeros((100, 200, 3), dtype=np.uint8)


def frame(index, time, xy=None, *, miss=False, reset=False, pixels=DARK):
    return MatchFrame(index, time, pixels, xy, xy is not None or miss, reset)


def test_exchange_and_trail_move_on_each_frame_and_reverse_after_new_evidence():
    session = MatchSession(200, 100, forecast_after=0.15)
    start = session.advance(frame(0, 0, (90, 41), reset=True), PEOPLE)
    assert start.waypoint_xy is None and start.ball_source == "label"
    session.advance(frame(1, 0.10, (95, 50)), PEOPLE)
    forecast = session.advance(frame(2, 0.17), PEOPLE)
    assert forecast.frame.time_s == 0.17
    assert forecast.waypoint_xy[1] > forecast.ball_xy[1]
    assert forecast.ball_source == "estimated" and forecast.waypoint_source == "velocity"
    np.testing.assert_allclose(forecast.ball_xy, [98.5 / 200, 56.3 / 100])
    np.testing.assert_allclose(forecast.ball_xy, forecast.trail_xy[-1])
    moved = session.advance(frame(3, 0.20, (100, 60)), PEOPLE)
    assert moved.frame.time_s == 0.20
    assert moved.waypoint_xy[1] > moved.ball_xy[1]
    assert not np.array_equal(forecast.waypoint_xy, moved.waypoint_xy)
    returned = session.advance(frame(4, 0.30, (97, 50)), PEOPLE)
    assert returned.waypoint_xy[1] < returned.ball_xy[1]
    np.testing.assert_allclose(returned.trail_xy[-1], returned.ball_xy)
    assert session.advance(frame(5, 0.34, reset=True), PEOPLE).ball_xy is None
    assert session.advance(frame(6, 0.4, (104, 52)), PEOPLE).waypoint_xy is None
    assert session.advance(frame(7, 0.5, (107, 55)), PEOPLE).waypoint_xy is not None


def test_no_stale_motion_after_a_missing_label_or_long_gap():
    session = MatchSession(200, 100, 0)
    session.advance(frame(0, 0.01, (90, 41), reset=True), PEOPLE)
    session.advance(frame(1, 0.10, (92, 45)), PEOPLE)
    missing = session.advance(frame(2, 0.14, miss=True), PEOPLE)
    assert (missing.ball_source, missing.waypoint_xy, missing.trajectory) == ("missing", None, None)
    assert len(missing.trail_xy) == 0
    first = session.advance(frame(3, 0.21, (94, 52)), PEOPLE)
    assert first.waypoint_xy is None and len(first.trail_xy) == 1
    ready = session.advance(frame(4, 0.30, (96, 60)), PEOPLE)
    assert ready.waypoint_xy is not None
    stale = session.advance(frame(5, 0.56), PEOPLE)
    assert stale.ball_xy is None and not len(stale.trail_xy)
    assert stale.trajectory is None and stale.waypoint_xy is None


def test_current_picture_can_locate_a_reversing_ball_before_another_label():
    session = MatchSession(200, 100, 0)

    def picture(x, y):
        rgb = DARK.copy()
        rgb[y - 1 : y + 2, x - 1 : x + 2] = [200, 240, 60]
        return rgb

    session.advance(frame(0, 0, (98, 50), pixels=picture(98, 50), reset=True), PEOPLE)
    session.advance(frame(1, 0.05, (98, 54), pixels=picture(98, 54)), PEOPLE)
    moving = session.advance(frame(2, 0.10, pixels=picture(98, 58)), PEOPLE)
    assert moving.ball_source == "estimated"
    assert moving.waypoint_xy[1] > moving.ball_xy[1]
    reversal = session.advance(frame(3, 0.15, pixels=picture(98, 54)), PEOPLE)
    np.testing.assert_allclose(reversal.ball_xy * [200, 100], [98, 54])
    assert reversal.waypoint_xy[1] < reversal.ball_xy[1]


def test_pose_loss_keeps_current_predictions_with_clean_training_inputs():
    calls = []
    long_calls = []

    class ShortModel:
        spec = SimpleNamespace(prefix_s=1.0)

        def predict(self, now, samples, **kwargs):
            calls.append((now, tuple(samples)))
            return np.array([0.5, 0.55])

    class LongModel:
        def reset(self):
            pass

        def predict(self, now, samples, point, velocity, *, waypoint_xy):
            long_calls.append((now, tuple(samples), point, velocity, waypoint_xy))
            return now + 2

    session = MatchSession(200, 100, 0, ShortModel(), LongModel())
    session.advance(frame(0, 0, (92, 42), reset=True), PEOPLE)
    session.advance(frame(1, 0.09, (96, 46)), PEOPLE)
    partial = session.advance(frame(2, 0.13), [NEAR])
    assert partial.waypoint_source == "model"
    np.testing.assert_allclose(partial.waypoint_xy, [0.5, 0.55])
    assert partial.trajectory == 2.13
    np.testing.assert_allclose(long_calls[-1][-1], partial.waypoint_xy)
    # Predicted and frame-tracked positions never become manual labels for either model.
    assert calls[-1][:2] == (0.13, ((0, 0.46, 0.42), (0.09, 0.48, 0.46)))
    assert long_calls[-1][:2] == calls[-1]
    session.advance(frame(3, 0.15, miss=True), PEOPLE)
    assert calls[-1][0] == 0.13 and long_calls[-1][0] == 0.13
