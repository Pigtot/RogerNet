# Play a licensed spectator clip and issue model-v1 ball forecasts as its marked frames arrive.
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from collections import deque
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rogernet.acquisition import http
from rogernet.acquisition.inventory import sha256_file
from rogernet.config import project_root
from rogernet.match_view.player_paths import player_forecast, read_player_marks
from rogernet.match_view.short_horizon import HORIZON_S, load_short_horizon
from rogernet.video.frames import stream_rgb
from rogernet.video.probe import frame_times

CATALOG = project_root() / "docs/demos/atp"
WEIGHTS_SHA = "82300ba83d76107f26fdfdaaadc451d69a218ad7c238a5442d07105f8c0c7e93"
GRU_WEIGHTS_SHA = "3572da360aa1c80b464a302a7ade253be4ef6f52b2f9fda3177c5eea510784f9"
WIDTH, VIDEO_HEIGHT, HEADER, FOOTER = 960, 540, 64, 60
TEAL, GOLD, INK = "#219e8b", "#fde725", "#111a22"
PRIOR = "#f2a4d7"


@dataclass(frozen=True)
class ForecastMiss:
    target_s: float
    observed_s: float
    forecast_xy: np.ndarray
    observed_xy: np.ndarray
    error_px: float


def score_due(pending, now, point, source_size, tolerance_s):
    """Pair a visible mark with the most recent unscored target already due in source time."""
    # Allow floating-point roundoff when a timestamp is exactly on a matching boundary.
    epsilon = 1e-9
    while pending and pending[0][0] < now - tolerance_s - epsilon:
        pending.popleft()
    if point is None:
        return None
    due = None
    while pending and pending[0][0] <= now + epsilon:
        due = pending.popleft()  # Later due targets are closer. Keep future targets queued.
    if due is None:
        return None
    target_s, forecast_xy = due
    error_px = float(np.linalg.norm((forecast_xy - point) * source_size))
    return ForecastMiss(target_s, now, forecast_xy, point, error_px)


def previous_symbol(draw, point):
    x, y = point
    for color, width in ((INK, 6), (PRIOR, 3)):
        draw.line([(x - 6, y - 6), (x + 6, y + 6)], fill=color, width=width)
        draw.line([(x - 6, y + 6), (x + 6, y - 6)], fill=color, width=width)


def read_marks(path, size, n_frames):
    marks = {}
    with path.open() as handle:
        for row in csv.DictReader(handle):
            index = int(row["frame"])
            if index in marks or not 0 <= index < n_frames:
                raise ValueError(f"Invalid or duplicate frame {index}")
            if not row["x_px"] and not row["y_px"]:
                marks[index] = None
                continue
            point = np.array([float(row["x_px"]), float(row["y_px"])]) / size
            if not np.all((0 <= point) & (point < 1)):
                raise ValueError(f"Ball mark outside the image on frame {index}")
            marks[index] = point
    if not any(p is not None for p in marks.values()):
        raise ValueError("This clip needs visible ball marks.")
    return marks


@lru_cache
def font(size, bold=False):
    from matplotlib import get_data_path

    face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / face), size)


def point_xy(point):
    return np.asarray(point) * [WIDTH, VIDEO_HEIGHT] + [0, HEADER]


def forecast_symbol(draw, point, index):
    x, y = point
    r = 7
    vertices = (
        [(x - r, y - r), (x + r, y - r), (x + r, y + r), (x - r, y + r)]
        if index == 0
        else [(x, y - r - 2), (x + r + 2, y), (x, y + r + 2), (x - r - 2, y)]
    )
    for color, width in [(INK, 5), ((TEAL, GOLD)[index], 3)]:
        draw.line([*vertices, vertices[0]], fill=color, width=width, joint="curve")


def projected_arc(start, predictions, lead):
    """Interpolate screen xy at time lead using the last mark and two issued endpoints."""
    # For a quadratic p(t) = p(0) + v*t + a*t², the two secant slopes fix v and a.
    near_slope = (predictions[0] - start) / 0.20
    far_slope = (predictions[1] - start) / 0.50
    bend = (far_slope - near_slope) / (0.50 - 0.20)
    t = np.asarray(lead)[..., None]
    return start + t * (near_slope + (t - 0.20) * bend)


@lru_cache
def ribbon_palette():
    from matplotlib import colormaps

    return colormaps["viridis"](np.linspace(0.0, 1.0, 60), bytes=True)[:, :3].tolist()


def draw_ribbon(canvas, start, predictions, elapsed):
    times = np.linspace(0.0, 0.50, 61)
    points = projected_arc(start, predictions, times)
    # A soft highlight advances across the translucent path between fresh forecasts.
    highlight = 0.25 * np.exp(-(((times[:-1] - elapsed) / 0.035) ** 2))[:, None]
    rgb = np.asarray(ribbon_palette())
    colours = np.round(rgb + (255 - rgb) * highlight).astype(int)
    # Ease in the new fill. The two measured forecast outputs always stay at their issued coordinates.
    phase = min(1.0, max(0.0, elapsed / 0.065))
    opacity = round(126 + 43 * phase * phase * (3 - 2 * phase))
    paint_ribbon(canvas, points, np.linspace(8, 3, len(points)), colours, alpha=opacity)


def paint_ribbon(canvas, points, widths, colours, *, alpha, foot_radius=None):
    # Limit the supersampled surface to the visible path. The rim stays legible on court lines.
    margin = max(widths) + 5
    bounds = np.array([points.min(axis=0) - margin, points.max(axis=0) + margin])
    left, top = np.maximum(np.floor(bounds[0]), [0, HEADER]).astype(int)
    right, bottom = np.minimum(np.ceil(bounds[1]), [WIDTH, HEADER + VIDEO_HEIGHT]).astype(int)
    if right <= left or bottom <= top:
        return
    # Supersample just the arc's bounding box so both edges stay smooth in a paused video.
    scale = 2
    layer = Image.new("RGBA", (scale * (right - left), scale * (bottom - top)))
    draw = ImageDraw.Draw(layer)
    centres = (points - [left, top]) * scale
    tangents = np.gradient(points, axis=0)
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    widths = scale * widths
    rim = normals * (widths + scale)[:, None]
    edge = normals * widths[:, None]
    outline = np.concatenate((centres + rim, (centres - rim)[::-1]))
    draw.polygon(list(map(tuple, outline)), fill=(15, 24, 33, 135))
    upper, lower = centres + edge, centres - edge
    for i, rgb in enumerate(colours):
        corners = [upper[i], upper[i + 1], lower[i + 1], lower[i]]
        draw.polygon(list(map(tuple, corners)), fill=(*map(int, rgb), alpha))
    if foot_radius:
        # A ground-plane ellipse shows where the motion estimate ends, including at a standstill.
        x, y = centres[-1]
        r = foot_radius * scale
        draw.ellipse(
            (x - r, y - r / 2, x + r, y + r / 2),
            fill=(206, 184, 252, 135),
            outline=(248, 241, 255, 225),
            width=scale,
        )
    layer = layer.resize((right - left, bottom - top), Image.Resampling.LANCZOS)
    canvas.paste(layer, (left, top), layer)


def overlay(rgb, info, now, trail, prediction, issued, miss=None, players=()):
    canvas = Image.new("RGB", (WIDTH, HEADER + VIDEO_HEIGHT + FOOTER), INK)
    canvas.paste(
        Image.fromarray(rgb).resize((WIDTH, VIDEO_HEIGHT), Image.Resampling.LANCZOS), (0, HEADER)
    )
    for path, radius in zip(players, (10, 7)):
        if path is None:
            continue
        points = point_xy(path)
        colours = np.linspace([128, 99, 226], [225, 196, 255], len(points) - 1)
        paint_ribbon(
            canvas,
            points,
            np.linspace(radius, radius * 0.48, len(points)),
            colours,
            alpha=158,
            foot_radius=radius,
        )
    if prediction is not None:
        draw_ribbon(
            canvas,
            point_xy(trail[-1][1]),
            np.asarray([point_xy(p) for p in prediction]),
            now - issued,
        )
    draw = ImageDraw.Draw(canvas)
    if trail and trail[-1][1] is not None and now - trail[-1][0] < HORIZON_S:
        point = trail[-1][1]
        x, y = point_xy(point)
        r = 5
        draw.ellipse((x - r, y - r, x + r, y + r), fill="white", outline=INK, width=2)
    if prediction is not None:
        for i, predicted in enumerate(prediction):
            if np.all((predicted >= 0) & (predicted < 1)):
                forecast_symbol(draw, point_xy(predicted), i)

    if miss is not None:
        x, y = point_xy(miss.observed_xy)
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="white", outline=INK, width=2)
        if np.all((miss.forecast_xy >= 0) & (miss.forecast_xy < 1)):
            previous_symbol(draw, point_xy(miss.forecast_xy))

    # Draw the text bands last, including when a forecast goes beyond the camera view.
    base = HEADER + VIDEO_HEIGHT
    draw.rectangle((0, 0, WIDTH, HEADER - 1), fill=INK)
    draw.rectangle((0, base, WIDTH, canvas.height), fill=INK)
    draw.text((16, 5), info["title"], font=font(23, True), fill="white")
    draw.text((17, 36), f"{info['event']}  ·  Interpolated path", font=font(16), fill="white")
    draw.text(
        (WIDTH - 16, 8), f"Source time  {now:.2f} s", font=font(19), fill="white", anchor="ra"
    )
    status = (
        f"Forecast issued at {issued:.2f} s" if prediction is not None else "Waiting for ball marks"
    )
    if miss is not None:
        status = f"Previous +0.20 s miss: {miss.error_px:.1f} source px"
    draw.text((WIDTH - 16, 37), status, font=font(15), fill="white", anchor="ra")
    y = base + 17
    draw.ellipse((17, y - 4, 25, y + 4), fill="white")
    draw.text((34, y), "Observed ball", font=font(17), fill="white", anchor="lm")
    for i, (x, label) in enumerate([(177, "Forecast +0.20 s"), (372, "Forecast +0.50 s")]):
        forecast_symbol(draw, (x, y), i)
        draw.text((x + 15, y), label, font=font(17), fill="white", anchor="lm")
    previous_symbol(draw, (571, y))
    draw.text((587, y), "Previous +0.20 s", font=font(17), fill="white", anchor="lm")
    draw.rounded_rectangle((755, y - 5, 778, y + 5), radius=5, fill="#c5acf5")
    draw.text((788, y), "Player path +1 s", font=font(17), fill="white", anchor="lm")
    credit = f"Video: {info['author']}  ·  {info['license']}  |  RogerNet overlay, excerpt, audio omitted"
    draw.text((17, base + 38), credit, font=font(14), fill="white")
    return canvas


def updates(source, info, marks, timestamps, model, gru=None, player_marks=None, *, subframes=1):
    from rogernet.match_view.forecast_panel import attach_panel

    first, last = min(marks), max(marks)
    seen = deque()
    trail = deque()
    feet = (deque(), deque())
    pending = deque()
    miss = None
    prediction = gru_prediction = issued = None
    with closing(stream_rgb(source, *info["size"])) as frames:
        for index, (now, rgb) in enumerate(zip(timestamps, frames, strict=True)):
            if index < first:
                continue
            if index > last:
                break
            if index in marks:
                point = marks[index]
                miss = score_due(pending, now, point, info["size"], model.spec.target_tolerance_s)
                while seen and now - seen[0][0] > model.spec.prefix_s + 1e-5:
                    seen.popleft()
                while trail and now - trail[0][0] > 1.4:
                    trail.popleft()
                seen.append((now, *(point if point is not None else (np.nan, np.nan))))
                trail.append((now, point))
                prediction = (
                    None
                    if point is None
                    else model.predict_all(
                        now, list(seen), model.image_size, scene_start_s=timestamps[first]
                    )
                )
                issued = now
                gru_prediction = None
                if prediction is not None:
                    pending.append((now + HORIZON_S, prediction[0].copy()))
                    if gru is not None:
                        gru_prediction = gru.predict_all(
                            now, list(seen), gru.image_size, scene_start_s=timestamps[first]
                        )
            if player_marks is not None and index in player_marks:
                for history, point in zip(feet, player_marks[index], strict=True):
                    history.append((now, point))
                    while history and now - history[0][0] > 1:
                        history.popleft()
            # Keep source pixels and marks fixed until their PTS. Animate the overlay between frames.
            period = 0.0
            if subframes > 1:
                period = (
                    timestamps[index + 1] - now
                    if index + 1 < len(timestamps)
                    else 1 / float(Fraction(info["fps"]))
                )
            for subframe in range(subframes):
                clock = now + period * subframe / subframes
                if issued is not None and clock >= issued + HORIZON_S:
                    prediction = gru_prediction = None
                if miss is not None and clock >= miss.observed_s + HORIZON_S:
                    miss = None
                if player_marks is None:
                    image = overlay(rgb, info, clock, trail, prediction, issued, miss)
                else:
                    players = [player_forecast(history, clock) for history in feet]
                    image = overlay(rgb, info, clock, trail, prediction, issued, miss, players)
                if gru is not None:
                    forecasts = (
                        {"Transformer": prediction, "GRU": gru_prediction}
                        if gru_prediction is not None
                        else {}
                    )
                    image = attach_panel(image, clock, trail, forecasts, issued)
                event = (
                    (index, prediction, gru_prediction)
                    if subframe == 0 and issued == now and prediction is not None
                    else None
                )
                yield clock, image, event


def play(frames):
    import matplotlib.pyplot as plt

    fig = plt.figure()
    fig.canvas.manager.set_window_title(
        "RogerNet replay  ·  Space pauses  ·  Right steps one frame"
    )
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    paused = step = False

    def on_key(event):
        nonlocal paused, step
        if event.key == " ":
            paused = not paused
        elif event.key == "right":
            paused = step = True

    fig.canvas.mpl_connect("key_press_event", on_key)
    artist = origin = None
    for now, image, _ in frames:
        if artist is None:
            fig.set_size_inches(image.width / 110, image.height / 110, forward=True)
            artist = ax.imshow(image)
            plt.show(block=False)
            origin = time.monotonic() - now
        else:
            artist.set_data(image)
        if not plt.fignum_exists(fig.number):
            break
        fig.canvas.draw_idle()
        plt.pause(max(0.001, origin + now - time.monotonic()))
        if paused:
            while paused and not step and plt.fignum_exists(fig.number):
                plt.pause(0.025)
            if not plt.fignum_exists(fig.number):
                break
            step = False
            origin = time.monotonic() - now
    plt.close(fig)


def record(frames, destination, info, *, subframes=1):
    destination.parent.mkdir(parents=True, exist_ok=True)
    first = next(frames)
    shape = f"{first[1].width}x{first[1].height}"
    with TemporaryDirectory(dir=destination.parent) as tmp:
        video = Path(tmp) / "excerpt.mp4"
        csv_path = video.with_suffix(".csv")
        command = [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            shape,
            "-framerate",
            str(subframes * Fraction(info["fps"])),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-metadata",
            f"comment=Footage: {info['author']}, {info['license_url']} Source: {info['source_page']}. RogerNet excerpt and overlays.",
            str(video),
        ]
        with (
            csv_path.open("w", newline="") as handle,
            subprocess.Popen(command, stdin=subprocess.PIPE) as encoder,
        ):
            writer = csv.writer(handle, lineterminator="\n")
            axes = ["x_020_frac", "y_020_frac", "x_050_frac", "y_050_frac"]
            writer.writerow(["source_frame", "issued_s", *axes, *["gru_" + col for col in axes]])
            assert encoder.stdin is not None
            try:
                for now, image, event in chain([first], frames):
                    encoder.stdin.write(image.tobytes())
                    if event is not None:
                        index, points, gru_points = event
                        gru_row = gru_points.ravel() if gru_points is not None else [""] * 4
                        writer.writerow([index, now, *points.ravel(), *gru_row])
            finally:
                encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg could not encode the overlay.")
        video.replace(destination)
        csv_path.replace(destination.with_suffix(".csv"))


def main():
    catalog = json.loads((CATALOG / "sources.json").read_text())
    parser = argparse.ArgumentParser(
        description="Replay spectator footage with live ball forecasts."
    )
    parser.add_argument("clip", choices=catalog)
    parser.add_argument(
        "--source", type=Path, help="Use a local copy of the original archived video"
    )
    parser.add_argument(
        "--fetch", action="store_true", help="Fetch the licensed original if missing"
    )
    parser.add_argument(
        "--model", type=Path, default=project_root() / "outputs/pretrained/model-v1"
    )
    parser.add_argument(
        "--gru",
        type=Path,
        default=project_root() / "outputs/pretrained/gru-v1",
        help="Comparison GRU from the same fit as the released transformer",
    )
    parser.add_argument(
        "--record", type=Path, help="Encode the replay and write its forecast times to CSV"
    )
    args = parser.parse_args()
    info = catalog[args.clip]
    source = args.source or project_root() / "data/raw/http" / info["filename"]
    if not source.exists() and args.fetch and args.source is None:
        basis = (
            f"{info['author']} licensed the footage under {info['license']}. {info['source_page']}"
        )
        source = http.fetch(
            info["url"],
            basis,
            info["filename"],
            revision=info["revision"],
            expected_sha256=info["sha256"],
        )
    if not source.is_file():
        parser.error("The source video is missing. Use --fetch or --source.")
    if sha256_file(source) != info["sha256"]:
        parser.error("The source differs from the annotated video.")
    checkpoint = args.model / "checkpoints/transformer.safetensors"
    if not checkpoint.is_file() or sha256_file(checkpoint) != WEIGHTS_SHA:
        parser.error("Unpack the model-v1 release as described in docs/pretrained-model.md.")
    model = load_short_horizon(args.model)
    if model is None or list(model.spec.horizons_s) != [0.2, 0.5]:
        parser.error("This view uses the two-horizon model-v1 release with MLX.")
    gru_checkpoint = args.gru / "checkpoints/gru.safetensors"
    if not gru_checkpoint.is_file() or sha256_file(gru_checkpoint) != GRU_WEIGHTS_SHA:
        parser.error("Unpack the comparison GRU as described in docs/demos/atp/README.md.")
    gru = load_short_horizon(args.gru, network="gru")
    if gru is None or gru.spec != model.spec or gru.image_size != model.image_size:
        parser.error("Both weights must use the same image size and timing settings.")
    timestamps = frame_times(source)
    marks = read_marks(CATALOG / f"{args.clip}-marks.csv", np.array(info["size"]), len(timestamps))
    player_marks = read_player_marks(
        CATALOG / f"{args.clip}-players.csv", np.array(info["size"]), len(timestamps)
    )
    subframes = 2 if args.record else 1
    with closing(
        updates(source, info, marks, timestamps, model, gru, player_marks, subframes=subframes)
    ) as frames:
        if args.record:
            record(frames, args.record, info, subframes=subframes)
        else:
            play(frames)


if __name__ == "__main__":
    main()
