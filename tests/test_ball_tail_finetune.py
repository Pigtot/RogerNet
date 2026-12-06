# Exercise the causal augmentation, lead-balanced selection and test lock without private footage.
import json

import numpy as np
import pytest
import torch

from rogernet.experiments.long_ball import flip
from rogernet.experiments.retired.ball_tail_finetune import compare, evaluate


def test_flip_preserves_padding_visibility_and_time():
    x = torch.tensor([[[0.0, 0.0, 0.0, -1.0], [0.25, 0.7, 1.0, -0.2], [0.0, 0.0, 0.0, 0.0]]])
    mirrored = flip(x)
    assert mirrored[0, :, 0].tolist() == [0.0, 0.75, 0.0]
    torch.testing.assert_close(mirrored[..., 1:], x[..., 1:])
    torch.testing.assert_close(flip(mirrored), x)


def test_selection_weights_leads_equally_and_protects_three_seconds():
    masks = np.array([[True, True, True], [True, False, False]])
    old = np.array([100.0, 100.0, 100.0])
    result = compare(old, np.array([97.0, 98.0, 99.0]), masks, ["a", "b"])
    assert result["passed"]
    assert result["gain_pct"] == pytest.approx(2)
    assert not compare(old, np.array([100.0, 95.0, 95.0]), masks, ["a", "b"])["passed"]


def test_rejected_validation_does_not_open_test_set(tmp_path):
    (tmp_path / "freeze.json").write_text(json.dumps({"selected": {"passed": False}}))
    with pytest.raises(ValueError, match="validation winner"):
        evaluate(tmp_path / "missing-cache", tmp_path)
