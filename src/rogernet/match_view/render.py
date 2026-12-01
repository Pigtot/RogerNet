# Draw the current video overlay and an independent, rotatable view of estimated body poses.
from __future__ import annotations

from functools import lru_cache
from math import cos, radians, sin
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rogernet.match_view.avatar import draw_avatar
from rogernet.match_view.pose import BONES
from rogernet.match_view.session import Moment
import itertools

VIDEO_W = 960
PANEL_W = 324
HEADER = 54
FOOTER = 39
BG, PANEL, GRID = "#ffffff", "#ffffff", "#cccccc"
TEXT, MUTED = "#171717", "#515151"
NEAR, FAR, BALL = "#171717", "#464646", "#171717"
SHOT, RETURN, YELLOW = "#20578a", "#a34416", "#ffde38"


@lru_cache
def _font(size: int, bold: bool = False):
    font_path = Path("/System/Library/Fonts/Supplemental")
    name = font_path / ("Times New Roman Bold.ttf" if bold else "Times New Roman.ttf")
    return ImageFont.truetype(str(name), size) if name.exists() else ImageFont.load_default(size)


def _text(draw, xy, label, size=15, color=TEXT, *, bold=False, anchor="la"):
    draw.text(xy, label, font=_font(size, bold), fill=color, anchor=anchor)


def _dot(draw, xy, radius, color, outline=None):
    x, y = xy
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius), fill=color, outline=outline, width=2
    )


def _body(draw, xy, color, width):
    # Keep a gap wherever the detector omitted a joint.
    for a, b in BONES:
        if a in xy and b in xy:
            line = [xy[a], xy[b]]
            draw.line(line, fill=BG, width=width + 2)
            draw.line(line, fill=color, width=width)
    for key, position in xy.items():
        _dot(draw, position, width if key == "head" else max(1, width / 2), color)


def _dashed(draw, points, color):
    # Preserve the dash spacing as the curved path changes direction.
    phase = 0.0
    for start, end in itertools.pairwise(points):
        start, end = np.asarray(start), np.asarray(end)
        length = np.linalg.norm(end - start)
        at = 0.0
        while at < length - 1e-6:
            step = min(length - at, (8 if phase < 8 else 13) - phase)
            if phase < 8:
                ends = [tuple(start + (end - start) * u / length) for u in (at, at + step)]
                draw.line(ends, fill=BG, width=5)
                draw.line(ends, fill=color, width=3)
            at += step
            phase = (phase + step) % 13


def _lead_mark(draw, point, seconds, width, video_top, video_bottom):
    x, y = point
    draw.rectangle((x - 4, y - 4, x + 4, y + 4), fill=TEXT, outline="white", width=1)
    # Keep the two labels on opposite sides when the ball passes the same location twice.
    label_x = x - 46 if seconds == 1 else x + 8
    label_x = int(np.clip(label_x, 3, width - 42))
    label_y = int(np.clip(y - 16 if seconds == 1 else y + 4, video_top + 2, video_bottom - 23))
    draw.rectangle((label_x, label_y, label_x + 35, label_y + 18), fill=BG, outline="#686868")
    _text(draw, (label_x + 4, label_y), f"+{seconds} s", 14)


def _portrait(draw, person, centre, yaw, color, characters):
    x0, y0 = centre
    for k in (-2, -1, 0, 1, 2):
        draw.line(
            [(x0 - 35 + k * 8, y0 + 72 - k * 2), (x0 + 28 + k * 8, y0 + 84 - k * 2)], fill=GRID
        )
        draw.line(
            [(x0 - 21 + k * 15, y0 + 70 + k * 3), (x0 + 12 + k * 15, y0 + 85 + k * 3)], fill=GRID
        )
    joints = person.get("joints3d", {}) if person else {}
    if "root" not in joints:
        _text(draw, centre, "Unavailable", 14, MUTED, anchor="mm")
        return
    # Orthographic camera orbits the pelvis. Vision supplies body-relative x,y,z.
    root = np.asarray(joints["root"])
    angle = radians(yaw)
    xy = {}
    depths = {}
    for key, point in joints.items():
        x, y, z = np.asarray(point) - root
        horizontal = cos(angle) * x + sin(angle) * z
        depth = -sin(angle) * x + cos(angle) * z
        xy[key] = (x0 + 72 * horizontal, y0 - 72 * y + 10 * depth)
        depths[key] = depth
    if characters:
        draw_avatar(draw, xy, color, depths=depths)
    else:
        _body(draw, xy, color, 4)


def draw_frame(
    moment: Moment, clip_id: str, *, yaw: float = 30, playback: str = "", characters: bool = False
) -> Image.Image:
    frame = moment.frame
    h, w = frame.rgb.shape[:2]
    video_h = round(h * VIDEO_W / w)
    width = VIDEO_W + PANEL_W
    # Letterbox very wide footage so that the pose panel keeps its full height.
    body_h = max(510, video_h)
    offset_y = HEADER + (body_h - video_h) // 2
    out = Image.new("RGB", (width, HEADER + body_h + FOOTER), BG)
    out.paste(
        Image.fromarray(frame.rgb)
        .convert("L")
        .resize((VIDEO_W, video_h), Image.Resampling.BILINEAR),
        (0, offset_y),
    )
    draw = ImageDraw.Draw(out)
    draw.rectangle((VIDEO_W, HEADER, width, HEADER + body_h), fill=PANEL)
    _text(draw, (20, 15), "Tennis match replay", 24, bold=True)
    _text(draw, (width - 19, 19), f"{clip_id}    /    {frame.time_s:.2f} s", 17, anchor="ra")
    draw.line((0, HEADER - 1, width, HEADER - 1), fill=TEXT)
    draw.line((VIDEO_W, HEADER, VIDEO_W, HEADER + body_h), fill=GRID)

    def pixels(points):
        return [tuple(p) for p in np.asarray(points) * [VIDEO_W, video_h] + [0, offset_y]]

    trail = pixels(moment.trail_xy) if len(moment.trail_xy) else []
    for i in range(1, len(trail)):
        age = i / (len(trail) - 1)
        thickness = 1 + round(3 * age)
        segment = trail[i - 1 : i + 1]
        draw.line(segment, fill="#534822", width=thickness + 2)
        draw.line(segment, fill=YELLOW, width=thickness)

    path = moment.trajectory
    if path is not None:
        coords = pixels(path.xy)
        first = coords[: path.turn_index + 1]
        draw.line(first, fill=BG, width=5)
        draw.line(first, fill=SHOT, width=3)
        _dashed(draw, coords[path.turn_index :], RETURN)
        for seconds in (1, 2):
            index = int(np.argmin(np.abs(path.lead_s - seconds)))
            _lead_mark(draw, coords[index], seconds, VIDEO_W, offset_y, offset_y + video_h)
    elif moment.ball_xy is not None and moment.waypoint_xy is not None:
        line = pixels([moment.ball_xy, moment.waypoint_xy])
        draw.line(line, fill=BG, width=4)
        draw.line(line, fill=SHOT, width=2)
        _dot(draw, line[-1], 4, SHOT, BG)

    for side, person in moment.players.items():
        xy = {
            k: (p[0] * VIDEO_W / w, offset_y + p[1] * video_h / h)
            for k, p in person["joints"].items()
        }
        color = NEAR if side == "near" else FAR
        if characters:
            draw_avatar(draw, xy, color)
        else:
            _body(draw, xy, color, 3 if side == "near" else 2)
    if moment.ball_xy is not None:
        position = pixels([moment.ball_xy])[0]
        fill = YELLOW if moment.ball_source == "label" else None
        _dot(draw, position, 6, fill, TEXT)
        _dot(draw, position, 4, fill, YELLOW)

    left = VIDEO_W + 20
    _text(draw, (left, 79), "Player poses", 23, bold=True)
    _text(draw, (left, 112), "3D estimates centred on each player", 15, MUTED)
    for i, (side, color) in enumerate((("near", NEAR), ("far", FAR))):
        centre = (left + 66 + i * 146, 232)
        _portrait(draw, moment.players.get(side), centre, yaw, color, characters)
        _text(
            draw, (centre[0], 328), side.capitalize() + " player", 16, color, bold=True, anchor="ma"
        )
    draw.line([(left, 366), (width - 20, 366)], fill=GRID)
    _text(draw, (left, 388), "Ball trajectory forecast", 21, bold=True)
    if path is not None:
        draw.line([(left, 438), (left + 30, 438)], fill=SHOT, width=3)
        _text(draw, (left + 38, 428), "Outgoing path", 16)
        _dashed(draw, [(left, 467), (left + 30, 467)], RETURN)
        _text(draw, (left + 38, 457), "Possible return", 16)
        _text(
            draw,
            (left, 496),
            f"Now {frame.time_s:.2f} s    →    {frame.time_s + path.lead_s[-1]:.2f} s",
            17,
            bold=True,
        )
        _text(draw, (left, 526), "Shape from a similar training rally", 15, MUTED)
    elif moment.waypoint_xy is not None:
        _text(draw, (left, 433), f"Short forecast for {frame.time_s + 0.2:.2f} s  (+0.20 s)", 16)
        source = (
            "Trained ball model" if moment.waypoint_source == "model" else "Recent ball velocity"
        )
        _text(draw, (left, 467), source, 15, MUTED)
    else:
        _text(draw, (left, 433), "Waiting for ball motion", 15, MUTED)
    bottom = HEADER + body_h
    draw.line((0, bottom, width, bottom), fill=GRID)
    draw.line(((19, bottom + 20), (42, bottom + 20)), fill="#6d5b1c", width=5)
    draw.line(((19, bottom + 20), (42, bottom + 20)), fill=YELLOW, width=3)
    source = {"label": "human mark", "estimated": "estimated position", "missing": "awaiting ball"}[
        moment.ball_source
    ]
    _text(draw, (50, bottom + 10), f"Recent ball trail  ·  {source}", 15, MUTED)
    if playback:
        _text(draw, (width - 18, bottom + 10), playback, 15, MUTED, anchor="ra")
    return out
