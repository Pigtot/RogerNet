# Check that the ATP replay issues and retires forecasts in the source video's clock.
from pathlib import Path

import numpy as np
from PIL import ImageColor

from rogernet.data.racketvision import RacketVisionSpec
from rogernet.match_view import pro_overlay
from rogernet.match_view.short_horizon import ShortHorizon
from rogernet.models.features import Normalizer


def known_offset_model():
    # The backend adds two known offsets in the model's 1920 × 1080 pixel space.
    # The actual reader, prefix builder, normalisation, replay clock and drawing all run.
    def forecast_pixels(inputs):
        return inputs["anchor"].numpy()[:, None] + [[96, 54], [-192, 162]]

    return ShortHorizon(
        Path("test-checkpoint"),
        (1920, 1080),
        RacketVisionSpec(),
        Normalizer([1.0, 1.0], [1.0, 1.0], 1.0),
        forecast_pixels,
    )


def test_replay_preserves_issued_forecasts_and_retires_them_in_a_gap(tmp_path, monkeypatch):
    model = known_offset_model()
    model_size = model.image_size
    size = (320, 180)
    times = [0.0, 0.5, 0.90, 1.00, 1.10, 1.21, 1.30, 1.50]
    labels = tmp_path / "marks.csv"
    labels.write_text("frame,x_px,y_px\n0,56,24\n2,120,64\n3,160,72\n7,80,90\n")
    marks = pro_overlay.read_marks(labels, np.array(size), len(times))
    info = {"size": size, "title": "Test", "event": "Practice", "author": "Test", "license": "Test"}

    def frames(source, width, height):
        for _ in times:
            yield np.zeros((height, width, 3), dtype=np.uint8)

    monkeypatch.setattr(pro_overlay, "stream_rgb", frames)
    original = list(pro_overlay.updates(None, info, marks, times, model))
    revised = dict(marks)
    revised[7] = np.array([0.75, 0.25])
    changed = list(pro_overlay.updates(None, info, revised, times, model))

    # At 1.00 s the source mark (160, 72) is (0.5, 0.4). Returned xy uses fractions again.
    expected = [[0.55, 0.45], [0.40, 0.55]]
    for replay, annotations in [(original, marks), (changed, revised)]:
        assert [event[0] for _, _, event in replay if event is not None] == [3, 7]
        np.testing.assert_allclose(replay[3][2][1], expected)
        # Also challenge predict_all directly with the later mark already present in its argument.
        all_rows = [(times[i], *point) for i, point in annotations.items()]
        np.testing.assert_allclose(model.predict_all(1.0, all_rows, model_size), expected)
        np.testing.assert_allclose(model.predict(1.0, all_rows, model_size), expected[0])
    assert not np.allclose(original[7][2][1], changed[7][2][1])

    # A previously issued square remains visible for 0.10 s, then expires before the next mark.
    # Inspect the video area only because the legend always contains a sample square.
    square = ImageColor.getrgb(pro_overlay.TEAL)
    visible = []
    for _, image, _ in original[4:7]:
        video = np.asarray(image)[
            pro_overlay.HEADER : pro_overlay.HEADER + pro_overlay.VIDEO_HEIGHT
        ]
        visible.append(np.any(np.all(video == square, axis=-1)))
    assert visible == [True, False, False]


def test_score_waits_for_later_mark_chooses_closest_due_forecast_and_expires(monkeypatch):
    times = [0.0, 0.8, 1.0, 1.04, 1.239, 1.25, 1.30, 1.451, 1.55, 1.81, 1.82]
    marks = {
        0: [0.1, 0.1],
        1: [0.3, 0.2],
        2: [0.30, 0.20],
        3: [0.40, 0.40],
        5: [0.50, 0.55],
        8: [0.45, 0.35],
        9: [0.40, 0.40],
        10: None,
    }

    def frames(*args):
        for _ in times:
            yield None

    monkeypatch.setattr(pro_overlay, "stream_rgb", frames)
    monkeypatch.setattr(
        pro_overlay, "overlay", lambda rgb, info, now, trail, pred, issued, miss: miss
    )
    replay = list(
        pro_overlay.updates(None, {"size": (320, 180)}, marks, times, known_offset_model())
    )
    scores = [miss for _, miss, _ in replay]
    assert scores[4] is None  # 1.20 is already due, but there is no new observation yet.
    miss = scores[5]
    assert miss.observed_s == 1.25 and np.isclose(miss.target_s, 1.24)
    np.testing.assert_allclose(miss.forecast_xy, [0.45, 0.45])  # issued at 1.04, not at 1.00
    np.testing.assert_allclose(miss.observed_xy, marks[5])
    np.testing.assert_allclose(miss.error_px, np.hypot(16, 18))
    assert scores[6] is miss  # The graphic persists between marks.
    assert scores[7] is None  # It expires after 0.20 s.
    assert scores[8] is None  # The 1.45 target is 0.10 s late.
    assert np.isclose(scores[9].target_s, 1.75)  # A mark exactly 0.06 s late qualifies.
    assert scores[10] is None  # An explicit missing mark clears the previous graphic immediately.


def test_translucent_projectile_curve_passes_through_both_forecasts():
    from PIL import Image

    start = np.array([120.0, 440.0])
    targets = np.array([[240.0, 200.0], [380.0, 340.0]])
    sample = pro_overlay.projected_arc(start, targets, [0, 0.20, 0.50])
    np.testing.assert_allclose(sample, np.vstack([start, targets]))
    # The interior follows the time quadratic, including its turn near the peak.
    mid = pro_overlay.projected_arc(start, targets, 0.35)
    assert mid[1] < targets[0, 1]
    base = (112, 96, 75)
    image = Image.new("RGB", (960, 664), base)
    pro_overlay.draw_ribbon(image, start, targets, 0.1)
    for lead in (0.07, 0.15, 0.24, 0.33, 0.41, 0.46):
        x, y = np.rint(pro_overlay.projected_arc(start, targets, lead)).astype(int)
        assert image.getpixel((x, y)) != base
    assert image.getpixel((0, 0)) == base
