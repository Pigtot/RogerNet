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
@pytest.mark.parametrize("image_position", [False, True])
@pytest.mark.parametrize("benchmark", [False, True], ids=["m2", "benchmark"])
def test_viewer_predicts_with_saved_training_weights_and_visible_prefix(
    tmp_path, backend, benchmark, image_position
):
    if backend == "mlx":
        pytest.importorskip("mlx.core", exc_type=ImportError)
        from rogernet.models.mlx_models import MLXTransformerForecaster, load_from_torch

    settings = {"d_model": 8, "heads": 2, "layers": 1, "ff": 16}
    norm = Normalizer(
        [15.0, 12.0], [3.0, 6.0], 1.0, image_size_px=[200, 100] if image_position else None
    )
    torch.manual_seed(4)
    model = TransformerForecaster(2, position_dims=2, input_features=norm.ball_features, **settings)
    config = {"window": {"max_prefix_labels": 4}, "train": {"backend": backend}}
    if benchmark:
        config.update(
            experiment="forecast_benchmark",
            seeds=[1, 2],
            source_revision="fixture",
            models={"RogerNet": settings},
        )
        (tmp_path / "protocol.json").write_text(
            json.dumps({"source_revision": "fixture", "image_height_width": [100, 200]})
        )
        stem = tmp_path / "seed2/checkpoints/RogerNet"
    else:
        config["models"] = {"transformer": settings}
        (tmp_path / "data").mkdir()
        (tmp_path / "data/provenance.json").write_text(
            json.dumps({"source": "racketvision-tennis", "image_shape_hw": [100, 200]})
        )
        stem = tmp_path / "checkpoints/transformer"
    stem.parent.mkdir(parents=True)
    if backend == "torch":
        torch.save(model.state_dict(), stem.with_suffix(".pt"))
    else:
        twin = MLXTransformerForecaster(
            2, position_dims=2, input_features=norm.ball_features, **settings
        )
        load_from_torch(twin, model)
        twin.save_weights(str(stem.with_suffix(".safetensors")))
    (tmp_path / "normalizer.json").write_text(json.dumps(norm.as_dict()))
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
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
    playback = load_short_horizon(tmp_path, seed=2 if benchmark else None)
    np.testing.assert_allclose(
        playback.predict(1.0, samples, (200, 100)), reference[0, 0] / [200, 100]
    )
    np.testing.assert_allclose(
        playback.predict(1.0, samples, (200, 100), horizon_s=0.5), reference[0, 1] / [200, 100]
    )
    assert playback.predict(1.0, samples, (100, 200)) is None
    assert playback.predict(1.0, samples, (200, 100), scene_start_s=0.5) is None
    assert playback.predict(1.0, samples[2:], (200, 100)) is None
