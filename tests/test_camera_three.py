# Verify the camera-shift augmentation preserves causal inputs and the promotion guardrails.
import torch

from rogernet.experiments.camera_three import gate, translated


def test_shift_uses_each_observed_time_and_preserves_unknown_rows():
    x = torch.tensor([[[0.0, 0.0, 0.0, -1.0], [0.96, 0.5, 1.0, -0.5], [0.3, 0.6, 1.0, 0.0]]])
    y = torch.tensor([[960.0, 540.0]])
    o, v = torch.tensor([[0.10, 0.0]]), torch.tensor([[0.02, -0.03]])
    obs, target = translated(x, y, o, v)
    torch.testing.assert_close(obs[0, 0], x[0, 0])
    torch.testing.assert_close(obs[0, 1], torch.tensor([0.0, 0.0, 0.0, -0.5]))
    torch.testing.assert_close(obs[0, 2], torch.tensor([0.4, 0.6, 1.0, 0.0]))
    torch.testing.assert_close(target, y + torch.tensor([[307.2, -97.2]]))
    other, _ = translated(x, y + 200, o, v)
    torch.testing.assert_close(other, obs)
    identical, same = translated(x, y, torch.zeros_like(o), torch.zeros_like(v))
    torch.testing.assert_close(identical, x)
    torch.testing.assert_close(same, y)


def test_camera_gate_requires_accuracy_stability_and_other_heads_unchanged():
    old = {
        "issues": 10,
        "visible": [8, 7, 7],
        "all": {"count": 7, "mean": 50.0, "p95": 125.0},
        "within_clip_spread": 99.0,
        "miss": [250.0, 240.0, 245.0],
    }
    new = old | {"miss": [244.0, 240.0, 245.0]}
    assert gate(old, new)
    assert not gate(old, new | {"miss": [249.0, 240.0, 245.0]})
    assert not gate(old, new | {"miss": [244.0, 220.0, 245.0]})
    assert not gate(old, new | {"all": {"count": 7, "mean": 50.0, "p95": 130.0}})
    assert not gate(old, new | {"within_clip_spread": 75.0})
