# Verify that playback uses the same normalization, masks and stored weights as training.

import json

import numpy as np
import pytest
import torch
import yaml

from rogernet.match_view.short_horizon import load_short_horizon
from rogernet.models.features import Normalizer, to_tensors
from rogernet.models.transformer import TransformerForecaster
from rogernet.training.train import predict_positions


@pytest.mark.parametrize("backend", ["torch", "mlx"])
def test_viewer_predicts_with_saved_training_weights_and_visible_prefix(tmp_path, backend):
    if backend == "mlx":
        pytest.importorskip("mlx.core", exc_type=ImportError)
        from rogernet.models.mlx_models import MLXTransformerForecaster, load_from_torch

    settings = {"d_model": 8, "heads": 2, "layers": 1, "ff": 16}
    torch.manual_seed(4)
    model = TransformerForecaster(2, position_dims=2, **settings)
    (tmp_path / "data").mkdir()
    ckpts = tmp_path / "checkpoints"
    ckpts.mkdir()
    if backend == "torch":
        torch.save(model.state_dict(), ckpts / "transformer.pt")
    else:
        twin = MLXTransformerForecaster(2, position_dims=2, **settings)
        load_from_torch(twin, model)
        twin.save_weights(str(ckpts / "transformer.safetensors"))
    norm = Normalizer([15.0, 12.0], [3.0, 6.0], 1.0)
    (tmp_path / "normalizer.json").write_text(json.dumps(norm.as_dict()))
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "window": {"max_prefix_labels": 4},
                "models": {"transformer": settings},
                "train": {"backend": backend},
            }
        )
    )
    (tmp_path / "data" / "provenance.json").write_text(
        json.dumps({"source": "racketvision-tennis", "image_shape_hw": [100, 200]})
    )
    # One left-pad slot, one invisible label, and a future row to discard entirely.
    samples = [(0.2, 0.6, 0.4), (0.4, np.nan, np.nan), (0.8, 0.5, 0.3), (1.1, 0.9, 0.9)]
    windows = {
        "prefix_obs": np.array([[[np.nan, np.nan], [120, 40], [np.nan, np.nan], [100, 30]]]),
        "prefix_mask": np.array([[False, True, False, True]]),
        "prefix_t": np.array([[-1.0, -0.8, -0.6, -0.2]]),
        "future_obs": np.zeros((1, 2, 2)),
        "future_true": np.zeros((1, 2, 2)),
        "future_mask": np.zeros((1, 2), dtype=bool),
    }
    reference = predict_positions(model, to_tensors(windows, norm), norm, torch.device("cpu"))
    playback = load_short_horizon(tmp_path)
    np.testing.assert_allclose(
        playback.predict(1.0, samples, (200, 100)), reference[0, 0] / [200, 100]
    )
    assert playback.predict(1.0, samples, (100, 200)) is None
    assert playback.predict(1.0, samples, (200, 100), scene_start_s=0.5) is None
    assert playback.predict(1.0, samples[2:], (200, 100)) is None
