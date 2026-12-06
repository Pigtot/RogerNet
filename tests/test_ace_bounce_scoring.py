# Test how the broadcast-coordinate benchmark counts missing forecasts and scores the original cutoff.
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/scoring/check_ace_bounces.py"
SPEC = importlib.util.spec_from_file_location("check_ace_bounces", SCRIPT)
score = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(score)


def test_unissued_contact_stays_in_denominator_and_later_forecast_cannot_replace_it():
    times = np.arange(21) / 30
    pos = np.stack([times * 60, times * 90, np.ones_like(times)], axis=1)
    issues = [{"time": t, "status": "no_landing"} for t in times]
    # +0.4 selects frame 3. +0.2 selects frame 9, never the later perfect forecast.
    issues[9].update(
        status="issued", contactTime=0.55, impactCenter=[33, 49], rebound100ms=[39, 58]
    )
    issues[10].update(status="issued", contactTime=0.5, impactCenter=[30, 45])
    reference = {"times": times, "positions": pos, "game": "a", "contacts": np.array([0.5])}
    trial = {
        "name": "a",
        "reconstructed": [{"index": 15, "curve": [30, 45], "line": [33, 49]}],
        "issues": issues,
    }
    report = score.summarize([trial], {"a": reference})
    assert [(r["issued"], r["marked"]) for r in report["forecast"]] == [(0, 1), (1, 1)]
    assert report["forecast"][0]["mean_impact_center_error_px"] is None
    assert report["events"][1]["impact_center_error_px"] == 5
    assert report["events"][1]["signed_time_error_s"] == pytest.approx(0.05)
    assert report["events"][1]["rebound_displacement_error_px_at_100ms"] == pytest.approx(0)
    assert report["interpolation"]["contact_curve_mean_px"] == 0
    assert report["interpolation"]["contact_linear_mean_px"] == 5


def test_no_frame_before_warning_is_reported_separately():
    times = np.arange(5) / 30
    ref = {
        "times": times,
        "positions": np.ones((5, 3)),
        "game": "a",
        "contacts": np.array([times[3]]),
    }
    trial = {
        "name": "a",
        "reconstructed": [],
        "issues": [{"time": t, "status": "insufficient_history"} for t in times],
    }
    report = score.summarize([trial], {"a": ref})
    assert all(r["status"] == "no_earlier_frame" for r in report["events"])
    assert all(r["issued"] == 0 and r["marked"] == 1 for r in report["forecast"])
