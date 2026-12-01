# Verify the half-second feature layout and causal velocity across a missing ball mark.
import numpy as np

from rogernet.experiments.half_second import forecast_inputs
from rogernet.models.features import Normalizer


def test_half_second_motion_uses_the_previous_visible_mark():
    norm = Normalizer([10, 20], [20, 10], 1.0, racket_scale=[10, 20], image_size_px=[200, 100])
    sample = {
        "prefix_obs": np.array([[[30, 30], [np.nan, np.nan], [50, 20]]]),
        "prefix_mask": np.array([[True, False, True]]),
        "prefix_t": np.array([[-0.5, -0.2, 0.0]]),
        "prefix_racket": np.full((1, 3, 5, 2), np.nan),
        "prefix_racket_mask": np.zeros((1, 3, 5), dtype=bool),
    }
    inputs = forecast_inputs(sample, norm)
    assert inputs["x"].shape == (1, 3, 24)
    np.testing.assert_allclose(inputs["x"][0, :, -3:], [[0, 0, 0], [0, 0, 0], [0.5, -0.5, 0.5]])
    np.testing.assert_allclose(inputs["x"][0, :, 2:4], [[-0.5, -0.6], [0, 0], [-0.5, -0.6]])
    np.testing.assert_array_equal(inputs["anchor"], [[50, 20]])
