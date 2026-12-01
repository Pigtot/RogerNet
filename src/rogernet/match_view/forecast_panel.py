# Draw a scrolling comparison of two ball forecasts in camera-image height.
from __future__ import annotations

from functools import lru_cache
from math import isfinite
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PANEL_WIDTH = 480
LEFT, TOP, RIGHT, BOTTOM = 67, 140, 457, 397
PAST_S, AHEAD_S = 1.4, 0.55
HORIZONS_S = (0.20, 0.50)
PAPER, INK, MUTED = "#fafbf8", "#16292b", "#43575a"
OBSERVED, TRANSFORMER, GRU = "#242c34", "#087666", "#7844a0"
MODEL_COLORS = {"Transformer": TRANSFORMER, "GRU": GRU}


@lru_cache
def _font(size, bold=False):
    from matplotlib import get_data_path

    face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / face), size)


def _x(relative_s):
    return round((relative_s + PAST_S) / (PAST_S + AHEAD_S) * (RIGHT - LEFT))


def _y(y_from_top):
    return round(y_from_top * (BOTTOM - TOP))


def _mark(draw, name, x, y):
    if name == "Observed":
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=OBSERVED)
    elif name == "Transformer":
        draw.rectangle((x - 7, y - 7, x + 7, y + 7), fill=PAPER, outline=TRANSFORMER, width=3)
    else:
        draw.polygon([(x, y - 5), (x - 5, y + 5), (x + 5, y + 5)], fill=GRU)


@lru_cache(maxsize=1)
def _background():
    # Axis geometry and labels are constant. Cache their raster so playback can stay real-time.
    panel = Image.new("RGB", (PANEL_WIDTH, 664), PAPER)
    d = ImageDraw.Draw(panel)
    d.text((21, 23), "Live forecast comparison", font=_font(28, True), fill=INK)
    for name, x in (("Observed", 29), ("Transformer", 164), ("GRU", 345)):
        _mark(d, name, x, 82)
        d.text((x + 14, 82), name, font=_font(18), fill=INK, anchor="lm")

    now_x = LEFT + _x(0)
    d.text((20, 107), "Height in camera image", font=_font(19, True), fill=INK)
    d.rectangle((now_x, TOP, RIGHT, BOTTOM), fill="#eaf3ed")
    for percent in (0, 25, 50, 75, 100):
        y = TOP + _y(1 - percent / 100)
        d.line((LEFT, y, RIGHT, y), fill="#ccd7d2", width=1)
        d.text((LEFT - 8, y), f"{percent}%", font=_font(16), fill=MUTED, anchor="rm")
    for seconds, value in [(-1, "−1.0"), (-0.5, "−0.5"), (0, "0"), (0.5, "+0.5")]:
        x = LEFT + _x(seconds)
        d.line((x, BOTTOM, x, BOTTOM + 5), fill=MUTED, width=1)
        d.text((x, BOTTOM + 9), value, font=_font(16), fill=MUTED, anchor="mt")
    d.line((now_x, TOP, now_x, BOTTOM), fill=INK, width=2)
    d.text((now_x, TOP - 7), "Now", font=_font(15, True), fill=INK, anchor="mb")
    d.text(
        ((LEFT + RIGHT) / 2, 438),
        "Seconds from current frame",
        font=_font(18),
        fill=MUTED,
        anchor="mt",
    )

    d.line((20, 484, 459, 484), fill="#bdccc4")
    d.text((20, 502), "Forecast height", font=_font(20, True), fill=INK)
    for x, horizon in [(327, "+0.20 s"), (430, "+0.50 s")]:
        d.text((x, 518), horizon, font=_font(17, True), fill=INK, anchor="mm")
    for name, y in (("Transformer", 554), ("GRU", 585)):
        _mark(d, name, 28, y)
        d.text((47, y), name, font=_font(18), fill=INK, anchor="lm")
    d.line((20, 612, 459, 612), fill="#bdccc4")
    d.text(
        (20, 634),
        "The ball ribbon follows the Transformer.",
        font=_font(18),
        fill=MUTED,
        anchor="lm",
    )
    return panel


def attach_panel(image, now, history, forecasts, issued):
    """Append a 480 px panel; times are source seconds and input xy fractions start at top left.

    history contains (timestamp, xy or None) observations. forecasts maps model names to
    [(x,y) at +0.20 s, (x,y) at +0.50 s] from issued. Pass None or {} after expiry.
    """
    panel = _background().copy()
    chart = panel.crop((LEFT, TOP, RIGHT + 1, BOTTOM + 1))
    d = ImageDraw.Draw(chart)
    previous = anchor = None
    observed = []
    for timestamp, point in history:
        if not now - PAST_S <= timestamp <= now:
            continue
        if point is None or not isfinite(point[1]):
            previous = None
            continue
        xy = (_x(timestamp - now), _y(point[1]))
        if previous is not None and 0 < timestamp - previous[0] <= 0.20 + 1e-9:
            d.line((previous[1], xy), fill=OBSERVED, width=2)
        observed.append(xy)
        previous = (timestamp, xy)
        if issued is not None and abs(timestamp - issued) <= 1e-6:
            anchor = xy
    for xy in observed:
        _mark(d, "Observed", *xy)

    text = ImageDraw.Draw(panel)
    for (name, color), row_y in zip(MODEL_COLORS.items(), (554, 585), strict=True):
        data = forecasts.get(name) if forecasts and issued is not None and issued <= now else None
        markers = []
        last = anchor
        for i, (lead, table_x) in enumerate(zip(HORIZONS_S, (327, 430), strict=True)):
            value = "—"
            if data is not None and isfinite(data[i][1]):
                y = float(data[i][1])
                xy = (_x(issued + lead - now), _y(y))
                if last is not None:
                    d.line([last, xy], fill=color, width=2)
                markers.append(xy)
                last = xy
                # Out-of-frame heights retain their real values here; the chart clips at its edges.
                value = f"{100 * (1 - y):.0f}%"
            else:
                last = None
            text.text((table_x, row_y), value, font=_font(19), fill=color, anchor="mm")
        for xy in markers:
            _mark(d, name, *xy)
    panel.paste(chart, (LEFT, TOP))
    result = Image.new("RGB", (image.width + PANEL_WIDTH, image.height), PAPER)
    result.paste(image, (0, 0))
    result.paste(panel, (image.width, 0))
    return result
