# Check that both baselines score identical held-out labels without crossing the camera cut.
from types import SimpleNamespace as NS

import numpy as np

from rogernet.match_view.evaluate import HORIZONS, _readout, _score_clip


def test_matched_pixel_errors_at_nominal_leads_with_nearby_targets_and_a_cut():
    times = np.array([0.0, 0.49, 0.70, 0.98, 1.49, 1.96, 2.02, 2.50])
    clip = NS(
        times_s=times,
        cuts_s=np.array([2.0]),
        label_frames=np.arange(len(times)),
        label_xy=np.array(
            [[0, 0], [40, 0], [80, 0], [np.nan, np.nan], [90, 0], [50, 0], [50, 0], [40, 0]]
        ),
        width=200,
        height=100,
    )
    path = NS(lead_s=HORIZONS, xy=np.array([[0.15, 0], [0.2, 0], [0.35, 0], [0.25, 0]]))
    cutoff = NS(frame=NS(index=0, reset=True, time_s=0.0, ball_xy=(0, 0)), trajectory=path)
    next_cut = NS(frame=NS(index=6, reset=True, time_s=2.02, ball_xy=(50, 0)), trajectory=None)
    rows = list(_score_clip(clip, [cutoff, next_cut]))
    coverage, issued, offsets, errors = map(np.asarray, zip(*rows, strict=True))
    np.testing.assert_array_equal(coverage[0], [True, True, True, False])
    np.testing.assert_allclose(offsets[0], [-0.01, np.nan, -0.01, np.nan])
    np.testing.assert_allclose(errors[0], [[10, 40], [np.nan, np.nan], [20, 90], [np.nan, np.nan]])
    assert issued.tolist() == [True, False]
    report = _readout(np.array(["match1", "match1"]), coverage, offsets, errors)
    assert report[0]["mean_trajectory_error_px"] == 10
    assert report[0]["mean_last_position_error_px"] == 40
    assert report[1]["forecasts_scored"] == 0
    assert report[1]["mean_last_position_error_px"] is None
