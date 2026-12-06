# Verify common-time revisions, conservative pair screening and the full-coverage validation gate.
import copy

import numpy as np
import torch

from rogernet.experiments.ball_consistency import accept, near_three, pairs


def test_exact_target_time_and_zero_slope_are_differentiable():
    a = torch.tensor([[0.0, 5.0]])
    b = torch.tensor([[100.0, 5.0]])
    c = torch.tensor([[200.0, 5.0]], requires_grad=True)
    p = near_three(a, b, c, torch.tensor([0.125]))
    torch.testing.assert_close(p, torch.tensor([[187.5, 5.0]]))
    p.sum().backward()
    assert torch.isfinite(c.grad).all()


def test_no_pair_across_clips_or_gaps_and_no_training_near_racket():
    rows = {
        "clip_id": np.array(["a", "a", "a", "b", "b"]),
        "t0": np.array([1.0, 1.12, 1.24, 1.36, 2.0]),
        "prefix_t": np.tile([-0.30, -0.18, -0.06], (5, 1)),
        "prefix_obs": np.tile([[100.0, 100.0], [120.0, 100.0], [140.0, 100.0]], (5, 1, 1)),
        "prefix_racket": np.full((5, 3, 2, 2), 600.0),
    }
    rows["prefix_racket"][2, -1, 0] = [145.0, 100.0]
    i, _, keep = pairs(rows)
    assert i.tolist() == [0, 1]
    assert keep.tolist() == [True, False]


def test_no_pass_by_dropping_issues_or_collapsing_to_static_locations():
    old = {
        "issues": 100,
        "visible": [10, 10, 10],
        "miss": [100] * 3,
        "within_clip_spread": 100,
        "travel": 100,
        "all": {"count": 60, "mean": 50, "p95": 120},
        "screened": {"count": 20, "mean": 50},
    }
    new = copy.deepcopy(old)
    new["miss"] = [96] * 3
    new["all"]["mean"] = new["screened"]["mean"] = 40
    assert accept(old, new)
    assert not accept(old, dict(new, issues=99))
    assert not accept(old, dict(new, within_clip_spread=0))
    assert not accept(old, dict(new, travel=0))
    assert not accept(old, dict(new, miss=[99] * 3))


def test_stability_objective_rejects_long_lead_harm_or_rare_large_revisions():
    from rogernet.experiments.ball_stability import passed

    old = {
        "issues": 100,
        "visible": [10, 10, 10],
        "miss": [100] * 3,
        "within_clip_spread": 100,
        "all": {"count": 60, "mean": 50, "p95": 120},
        "screened": {"count": 20},
    }
    new = copy.deepcopy(old)
    new["all"].update(mean=40, p95=100)
    assert passed(old, new)
    assert not passed(old, dict(new, miss=[90, 90, 102]))
    assert not passed(old, dict(new, within_clip_spread=89))
    new["all"]["p95"] = 118
    assert not passed(old, new)
