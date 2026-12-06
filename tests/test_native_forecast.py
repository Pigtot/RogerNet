# Check the app's padded image-coordinate inputs against normal training-time inference.
import numpy as np
import pytest
import torch

from rogernet.experiments.native_export import HORIZONS, NativeForecast
from rogernet.models.features import Normalizer, prefix_tensors
from rogernet.models.transformer import TransformerForecaster
from rogernet.training.train import predict_positions


@pytest.mark.parametrize(
    "model_args", [{}, {"readout": "ordered", "prefix_steps": 8, "local_motion": True}]
)
@pytest.mark.parametrize("image_context", [False, True])
def test_native_coordinates_match_training_with_padding_and_trailing_misses(
    model_args, image_context
):
    size = np.array([1920, 1080])
    norm = Normalizer([151, 161], [252, 275], 1.0)
    if image_context:
        norm.image_size_px = size.tolist()
    torch.manual_seed(14)
    model = TransformerForecaster(
        len(HORIZONS),
        d_model=16,
        heads=4,
        layers=2,
        position_dims=2,
        ball_features=norm.ball_features,
        **model_args,
    )
    model.eval()
    sample = np.array(
        [
            [0, 0, 0, -1],
            [0, 0, 0, -1],
            [0.25, 0.34, 1, -0.92],
            [0, 0, 0, -0.74],
            [0.47, 0.29, 1, -0.6],
            [0.64, 0.45, 1, -0.42],
            [0.61, 0.52, 1, -0.19],
            [0, 0, 0, -0.05],
        ],
        dtype=np.float32,
    )[None]
    mask = sample[..., 2].astype(bool)
    prefix = {
        "prefix_mask": mask,
        "prefix_obs": np.where(mask[..., None], sample[..., :2] * size, np.nan),
        "prefix_t": sample[..., 3],
    }
    target = predict_positions(model, prefix_tensors(prefix, norm), norm, torch.device("cpu"))
    with torch.no_grad():
        actual = NativeForecast(model, norm, size.tolist())(torch.from_numpy(sample)).numpy() * size
    np.testing.assert_allclose(actual, target, atol=0.001, rtol=0)
