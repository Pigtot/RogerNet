# Keep sparse contact scoring causal, paired and explicit about uncertainty and absent forecasts.
import runpy
from pathlib import Path

import pytest

scorer = runpy.run_path(str(Path(__file__).parents[1] / "scripts/scoring/evaluate_shot_bounces.py"))
measure = scorer["measure"]
compare = scorer["compare"]


def test_contact_time_uncertainty_and_causal_guard():
    event = {"seconds": 8, "time_range_s": [7.95, 8.05], "ground_px": [0, 0], "radius_px": 5}
    issue = {"status": "issued", "lastDetection": 7.5, "x": 3, "y": 4, "contact": 8.05}
    hit = measure(issue, event, 7.5)
    assert hit["inside_both"] and hit["outside_radius_px"] == hit["outside_interval_ms"] == 0
    miss = measure(dict(issue, x=6, y=8, contact=7.9), event, 7.5)
    assert not miss["inside_both"]
    assert miss["outside_radius_px"] == 5
    assert miss["signed_time_ms"] == pytest.approx(-100)
    assert miss["outside_interval_ms"] == pytest.approx(50)
    with pytest.raises(ValueError, match="Noncausal"):
        measure(dict(issue, lastDetection=7.501), event, 7.5)
    with pytest.raises(ValueError, match="expired"):
        measure(dict(issue, contact=7.5), event, 7.5)


def test_absent_contact_counts_against_coverage_and_stays_out_of_paired_error():
    event = {"seconds": 8, "time_range_s": [7.95, 8.05], "ground_px": [0, 0], "radius_px": 5}
    issue = {"status": "issued", "lastDetection": 7.5, "x": 3, "y": 4, "contact": 8}
    hit = measure(issue, event, 7.5)
    miss = measure(dict(issue, x=6, y=8), event, 7.5)
    result = compare(
        [
            {"baseline": miss, "candidate": hit},
            {"baseline": hit, "candidate": {"status": "no_landing"}},
        ]
    )
    assert result["all"]["candidate"]["eligible"] == 2
    assert result["all"]["candidate"]["issued"] == 1
    assert result["all"]["baseline"]["mean_px"] == 7.5
    assert result["paired"]["baseline"]["mean_px"] == 10
    assert result["paired"]["candidate"]["mean_px"] == 5
    assert result["candidate_closer_px"] == 1
