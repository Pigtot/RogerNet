# Verify clock alignment, missing ball marks and out-of-frame heights in the live graph.
from PIL import Image, ImageChops, ImageColor

from rogernet.match_view import forecast_panel as panel


def test_forecasts_stay_at_issued_time_and_leave_original_video_untouched():
    frame = Image.new("RGB", (960, 664), "#234567")
    forecasts = {"Transformer": [(0.4, 0.30), (0.5, 0.40)], "GRU": [(0.5, 0.65), (0.6, -0.1)]}
    sample = panel.attach_panel(frame, 1.1, [(1.0, (0.4, 0.5))], forecasts, 1.0)
    assert sample.size == (1440, 664)
    assert ImageChops.difference(frame, sample.crop((0, 0, *frame.size))).getbbox() is None
    # The +0.20 s marker is only 0.10 s ahead of THIS frame. Screen y increases downwards.
    x = frame.width + panel.LEFT + panel._x(0.10)
    y = panel.TOP + panel._y(0.65)
    assert sample.getpixel((x, y)) == ImageColor.getrgb(panel.GRU)
    without = panel.attach_panel(frame, 1.1, [(1.0, (0.4, 0.5))], {}, None)
    assert without.getpixel((x, y)) != sample.getpixel((x, y))


def test_visible_points_are_connected_only_across_short_uninterrupted_intervals():
    frame = Image.new("RGB", (960, 664))
    start, end = (0.88, (0.5, 0.4)), (1.0, (0.5, 0.6))
    adjacent = panel.attach_panel(frame, 1.0, [start, end], {}, None)
    gap = panel.attach_panel(frame, 1.0, [start, (0.94, None), end], {}, None)
    x = frame.width + panel.LEFT + panel._x(-0.06)
    y = panel.TOP + panel._y(0.5)
    assert adjacent.getpixel((x, y)) == ImageColor.getrgb(panel.OBSERVED)
    assert gap.getpixel((x, y)) != adjacent.getpixel((x, y))
    # An accidentally supplied later observation must never appear early.
    future = panel.attach_panel(frame, 1.0, [start, (0.94, None), end, (1.1, (0.4, 0.9))], {}, None)
    assert ImageChops.difference(gap, future).getbbox() is None
