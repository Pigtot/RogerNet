# Regression checks for sparse-label scoring, true frame matches, future leakage, and camera cuts.
import pytest

from rogernet.evaluation.ball_tracking import match_observations, summarize


def point(t, x=None):
    return {"t": t, "x": x, "y": x}


def test_exact_frames_holdout_uncertainty_and_causal_carry():
    marks = [point(1.0, 0.1), point(1.1, 0.5), point(1.2), point(1.4, 0.6)]
    detections = [point(1.0000003, 0.1), point(1.133333, 0.5), point(1.4, 0.9)]
    rows = list(match_observations(marks, detections, [], [], 1920, 1080))
    exact = summarize([r for r in rows if r["policy"] == "exact_frame"])
    past = summarize([r for r in rows if r["policy"] == "past_180ms"])
    assert (exact["visible"], exact["visible_with_estimate"], exact["wrong_locations"]) == (3, 2, 1)
    assert exact["correct_by_fraction_diagonal"]["0.01"] == 1
    assert (past["unreadable"], past["unreadable_with_estimate"], past["wrong_locations"]) == (
        1,
        1,
        2,
    )
    assert exact["eligible_pairs"] == 1 and exact["hit_pairs"] == 0


def test_pairs_never_bridge_missing_rows_long_gaps_or_camera_edits():
    marks = [
        point(t, x)
        for t, x in [
            (0.1, 0.1),
            (0.2, 0.2),
            (0.3, 0.3),
            (0.5, 0.4),
            (0.55, None),
            (0.6, 0.6),
            (1.1, 0.7),
            (1.2, 0.8),
        ]
    ]
    detections = [r for r in marks if r["x"] is not None]
    rows = list(match_observations(marks, detections, [0.27], [0.41], 1920, 1080))
    for policy in ("exact_frame", "past_180ms"):
        score = summarize([r for r in rows if r["policy"] == policy])
        assert (score["eligible_pairs"], score["hit_pairs"]) == (3, 2)
    for cut_side in (("reference", [0.42], []), ("detected", [], [0.42])):
        result = list(
            match_observations([point(0.43, 0.6)], [point(0.4, 0.6)], *cut_side[1:], 1920, 1080)
        )
        assert all(r["detection_t"] is None for r in result)


def test_fails_on_duplicate_or_invalid_detections():
    for bad in ([point(2, 0.4), point(2, 0.5)], [point(1, 1.1)]):
        with pytest.raises(ValueError):
            list(match_observations([point(2, 0.5)], bad, [], [], 1920, 1080))


def test_forecast_join_requires_exact_target_and_same_camera_footage():
    from rogernet.evaluation.ball_tracking import grade_forecast_targets

    marks = [point(0.3, 0.8), point(1.0, 0.5), point(1.5, 0.7), point(2.0, 0.4), point(2.5, 0.4)]
    output = [
        {
            "horizon": 0.5,
            "cutoff": 0.5,
            "target": 1.0,
            "anchorTime": 0.45,
            "historyStart": 0.1,
            "xy": {"repeat": [0.5, 0.5]},
        },
        {
            "horizon": 0.5,
            "cutoff": 1.5,
            "target": 2.0,
            "anchorTime": 1.4,
            "historyStart": 1.11,
            "xy": {"repeat": [0.3, 0.3]},
        },
        {
            "horizon": 0.5,
            "cutoff": 2.01,
            "target": 2.51,
            "anchorTime": 1.99,
            "historyStart": 1.6,
            "xy": {"repeat": [0.4, 0.4]},
        },
    ]
    judged = list(grade_forecast_targets(marks, [1.25], output, 1920, 1080, 0.5))
    assert [r["target"] for r in judged] == [1.0, 2.0, 2.5]
    assert judged[0]["errors_px"] == {"repeat": 0.0}
    assert judged[1]["uses_prior_shot"] and not judged[1]["errors_px"]
    assert not judged[2]["issued"]


def test_forecast_rejects_future_anchor():
    from rogernet.evaluation.ball_tracking import grade_forecast_targets

    bad = {
        "horizon": 0.5,
        "cutoff": 0.5,
        "target": 1.0,
        "anchorTime": 0.51,
        "historyStart": 0.2,
        "xy": {},
    }
    with pytest.raises(ValueError, match="Noncausal"):
        list(grade_forecast_targets([point(1.0, 0.5)], [], [bad], 1920, 1080, 0.5))
