# Verify that better average placement cannot hide loss of coverage or close joint matches.
import json
from itertools import combinations
from pathlib import Path

import pytest

from rogernet.experiments.pose_motion_context import qualifies


def test_requires_mean_gain_and_retains_issued_close_joints():
    score = {
        "joints": 1000,
        "priorJoints": 1000,
        "model": 97,
        "previousScreen": 100,
        "issued": 100,
        "priorIssued": 100,
        "hits15": 50,
        "priorHits15": 55,
    }
    assert qualifies(score, 0.03)
    assert not qualifies(dict(score, hits15=49), 0.03)
    assert not qualifies(dict(score, issued=97), 0.03)
    assert not qualifies(dict(score, joints=979), 0.03)
    assert not qualifies(dict(score, model=100), 0)


@pytest.mark.skipif(
    not (
        (Path(__file__).resolve().parents[1] / "docs/benchmarks") / "player-placement-context.json"
    ).is_file(),
    reason="Requires local study results",
)
def test_archived_selection_and_disjoint_recordings():
    path = Path(__file__).resolve().parents[1] / "docs/benchmarks/player-placement-context.json"
    data = json.loads(path.read_text())
    groups = [
        {v.split("_")[0] for v in data["split"][key]} for key in ("training", "validation", "fresh")
    ]
    assert [len(g) for g in groups] == [144, 12, 25]
    assert all(a.isdisjoint(b) for a, b in combinations(groups, 2))
    selected = []
    for side in ("near", "far"):
        decisions = []
        for name, threshold in [("native_validation", 0.03), ("native_fresh_candidate", 0)]:
            row = data[name][side]["3.0"]
            score = dict(
                row,
                model=row["mean_px"] * row["joints"],
                previousScreen=row["previous_mean_px"] * row["joints"],
            )
            decisions.append(qualifies(score, threshold))
        if all(decisions):
            selected.append(side)
    assert selected == data["selected_sides"] == ["near"]
