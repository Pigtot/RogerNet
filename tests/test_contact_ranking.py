# Protect the new selector's time boundary, physical choices, coverage and graded display.
import json
from types import SimpleNamespace

import numpy as np
import pytest

from rogernet.experiments.contact_ranking import ROOT, choose, feature, raw_feature_grid

DOC = ROOT / "docs/benchmarks"


def test_features_do_not_see_future_or_source_id():
    xy = np.column_stack((np.arange(40) * 2 + 50.0, np.arange(40) + 10.0))
    xy[15] = np.nan
    c = {"corners": [{"x": x, "y": y} for x, y in [(0.3, 0.3), (0.7, 0.3), (0.2, 0.8), (0.8, 0.8)]]}
    r = SimpleNamespace(xy=xy, court=c, key="unrelated")
    base = np.array([0.4, 0.4, 0.45, 0.4, 0.4])
    pp = np.empty((0, 9))
    first = feature(r, 20, base, pp)
    r.xy[21:] = [999, 11]
    r.key = "different"
    np.testing.assert_array_equal(first, feature(r, 20, base, pp))
    assert len(first) == 76 and feature(r, -1, base, pp) is None


def test_chooser_keeps_native_or_an_existing_flight_only():
    base = np.array([0.3, 0.3, 0.4, 0.3, 0.3])
    paths = np.array([[0.4, 0.4, 0.2, 0.25, 1.0, -2.0, 0.0, 0.4, 0.401]])
    delta = np.array([128.0, 72.0, -90.0])
    q, j = choose(base, paths, delta, 1.0)
    np.testing.assert_allclose(q, paths[0, :3])
    assert j == 0
    for b, options, step in [
        (base, paths, np.zeros(3)),
        (base, paths[:0], delta),
        (np.array([0.3, 0.3, 1.2, 0.3, 0.3]), paths, delta),
    ]:
        q, j = choose(b, options, step, 1.0)
        np.testing.assert_array_equal(q, b[:3])
        assert j == -1


def test_raw_measurements_are_never_duplicated_or_borrowed_from_later_video():
    grid = raw_feature_grid(
        [
            {"t": 0.91, "x": 0.2, "y": 0.3},
            {"t": 0.975, "x": 0.4, "y": 0.6},
            {"t": 1.00000001, "x": 0.99, "y": 0.99},
        ],
        1.0,
    )
    assert np.isfinite(grid[:, 0]).sum() == 2
    np.testing.assert_allclose(grid[-1], [512.0, 432.0])
    assert np.isnan(grid[-2]).all()


@pytest.mark.skipif(
    not (DOC / "contact-ranking-examples.json").is_file(), reason="Requires local study results"
)
def test_rendered_examples_end_at_scored_contacts():
    for r in json.loads((DOC / "contact-ranking-examples.json").read_text()):
        start = np.asarray(r["nativeTrace"])[0, 0]
        assert abs(start) < 1e-8 and abs(r["researchTrace"][0][0]) < 1e-8
        for field, score in [
            ("nativeTrace", "baseline_error_px"),
            ("researchTrace", "candidate_error_px"),
        ]:
            coordinates = np.array(r[field])
            assert np.all(np.diff(coordinates[:, 0]) > 0)
            err = np.linalg.norm(coordinates[-1, 1:] - r["actual_center_px"])
            assert err == pytest.approx(r[score], abs=1e-6)
        assert all(m[0] <= 0 for m in r["past"]) and all(m[0] > 0 for m in r["later_marks"])


@pytest.mark.skipif(
    not (DOC / "contact-turn-transfer.json").is_file(), reason="Requires local study results"
)
def test_transfer_report_reconciles_with_event_level_grades():
    saved = json.loads((DOC / "contact-turn-transfer.json").read_text())
    for split, events in saved["events"].items():
        for key in ("baseline", "candidate"):
            summary = saved["scores"][split]["all"][key]
            issued = [r[key] for r in events if r[key]["status"] == "issued"]
            assert summary["issued"] == len(issued)
            assert summary["eligible"] == len(events)
            assert summary["inside_both"] == sum(m["inside_both"] for m in issued)
            if issued:
                assert summary["mean_px"] == pytest.approx(
                    np.mean([r["distance_px"] for r in issued])
                )


@pytest.mark.skipif(
    not (DOC / "raw-contact-panel.json").is_file()
    or not (DOC / "raw-contact-dev-marks.json").is_file()
    or not (DOC / "raw-contact-dev-results.json").is_file(),
    reason="Requires local study results",
)
def test_new_film_panel_keeps_confirmation_out_of_scoring():
    panel = json.loads((DOC / "raw-contact-panel.json").read_text())
    marks = json.loads((DOC / "raw-contact-dev-marks.json").read_text())["events"]
    ground = {r["group"]: r for r in marks}
    assert len(panel["clips"]) == 8 and len({r["sha256"] for r in panel["clips"]}) == 8
    assert set(ground) == {r["group"] for r in panel["clips"] if r["panel"] == "development"}
    for frame in ground.values():
        assert (
            frame["reference_time_s"]
            < frame["time_range_s"][0]
            <= frame["seconds"]
            <= frame["time_range_s"][1]
        )
        assert all(0 <= v <= 1 for corner in frame["court"]["corners"] for v in corner.values())
    result = json.loads((DOC / "raw-contact-dev-results.json").read_text())
    for rows in result["events"].values():
        assert {r["clip"].split("_")[0] for r in rows} == set(ground)
        for r in rows:
            if r["baseline"]["status"] == "issued":
                assert r["candidate"]["status"] == "issued"
                assert r["tick"] / 12 < ground[r["clip"].split("_")[0]]["seconds"]
