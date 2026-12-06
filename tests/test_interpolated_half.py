# Check that a reconstructed interior mark uses measured times without changing observations or targets.
import numpy as np
import pytest

from rogernet.experiments.retired.interpolated_half import reconstruct_one


def test_irregular_past_times_and_pinned_endpoints():
    times = np.array([[-0.3, -0.24, -0.1]])
    xy = np.array([[[10.0, 20.0], [999.0, 300.0], [50.0, 0.0]]])
    source = xy.copy()
    rebuilt, indices = reconstruct_one(times, xy, np.ones_like(times, dtype=bool))
    assert indices.tolist() == [1]
    np.testing.assert_allclose(rebuilt[0, 1], [22.0, 14.0])
    np.testing.assert_equal(rebuilt[0, [0, 2]], source[0, [0, 2]])
    np.testing.assert_equal(xy, source)
    xy[0, 1] = [-101, -120]  # The score label is unavailable while estimating the point.
    again, _ = reconstruct_one(times, xy, np.ones_like(times, dtype=bool))
    np.testing.assert_equal(again, rebuilt)


@pytest.mark.parametrize(
    "times,mask",
    [
        ([-0.4, -0.12, -0.05], [True, True, True]),
        ([-0.2, -0.1, 0], [True, False, True]),
        ([-0.2, -0.1, 0], [False, True, True]),
        ([-0.2, -0.2, 0], [True, True, True]),
    ],
)
def test_unsupported_interpolation_stays_missing_or_unchanged(times, mask):
    xy = np.array([[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]])
    rebuilt, indices = reconstruct_one([times], xy, [mask])
    np.testing.assert_equal(rebuilt, xy)
    assert indices.tolist() == [-1]


def test_never_uses_a_future_observation():
    with pytest.raises(ValueError, match="at or before"):
        reconstruct_one([[-0.1, 0, 0.05]], np.zeros((1, 3, 2)), [[True, True, True]])
