# Check symmetry of the augmented match examples and audit the chosen pose checkpoint.
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rogernet.experiments.finetune_match_pose import mirror
from rogernet.models.player_pose import JOINTS


def test_mirror_swaps_anatomical_sides_and_preserves_missingness():
    x = torch.arange(15 * 18).float().reshape(1, 15, 18)
    y = torch.arange(3 * 15 * 2).float().reshape(1, 3, 15, 2)
    m = torch.ones(1, 3, 15, dtype=torch.bool)
    left, right = JOINTS.index("leftWrist"), JOINTS.index("rightWrist")
    m[:, 2, left] = False
    reflected = mirror(x, y, m)
    assert not reflected[2][0, 2, right]
    assert torch.equal(reflected[0][0, right, 0::3], -x[0, left, 0::3])
    assert torch.equal(reflected[1][0, :, right, 1], y[0, :, left, 1])
    for before, after in zip((x, y, m), mirror(*reflected), strict=True):
        assert torch.equal(before, after)


@pytest.mark.skipif(
    not (
        (Path(__file__).resolve().parents[1] / "docs/benchmarks") / "pose-shape-finetune.json"
    ).is_file(),
    reason="Requires local study results",
)
def test_frozen_shipping_gate_matches_recorded_joint_sums():
    p = Path(__file__).resolve().parents[1] / "docs/benchmarks/pose-shape-finetune.json"
    run = json.loads(p.read_text())
    sets = [
        set(run["protocol"]["train"]),
        set(run["protocol"]["validation"]),
        set(run["confirmation-freeze"]["names"]),
    ]
    assert [len(g) for g in sets] == [144, 12, 24]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    result = run["result"]
    ratio = np.array(result["candidate_shape_px"]) / result["baseline_shape_px"]
    assert result["passed"] and ratio[:, 2].mean() <= 0.98 and ratio.max() <= 1.02
    for leads in result["native"].values():
        for row in leads.values():
            assert row["issued"] == row["priorIssued"] and row["joints"] == row["priorJoints"]
            assert row["model"] / row["previousScreen"] <= 1.01
