# Play or record the ball forecaster as synthetic image positions arrive one at a time.

from __future__ import annotations

import argparse
import csv
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from rogernet.match_view.short_horizon import HORIZON_S, ShortHorizon, load_short_horizon

IMAGE_SIZE = (1920, 1080)
UPDATES_PER_SECOND = 2  # Each 0.20 s of example time stays on screen for 0.50 s.
N_MARKS = 17


def stream_positions():
    """An invented arc in image pixels. Each update reveals one more position."""
    for sample in range(N_MARKS):
        t = round(sample * HORIZON_S, 2)
        yield t, 510 + 220 * t, 680 - 240 * t + 80 * t**2


@contextmanager
def video_writer(fig, record: Path | None):
    """Publish the MP4 only after ffmpeg has encoded every frame."""
    if record is None:
        yield None
        return
    from matplotlib.animation import FFMpegWriter

    record.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=record.parent) as directory:
        temp_clip = Path(directory) / "clip.mp4"
        writer = FFMpegWriter(
            fps=UPDATES_PER_SECOND,
            codec="libx264",
            extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )
        with writer.saving(fig, str(temp_clip), dpi=fig.dpi):
            yield writer
        temp_clip.replace(record)


def run(model: ShortHorizon, record: Path | None) -> None:
    import matplotlib

    if record:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D

    if model.image_size != IMAGE_SIZE:
        raise ValueError(f"This demo expects a checkpoint for {IMAGE_SIZE} images")

    # Keep the full trail for the reader. The model gets its usual one-second input window.
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=120)
    fig.subplots_adjust(left=0.12, right=0.80, top=0.77, bottom=0.28)
    fig.text(0.055, 0.91, "Forecasting the next ball position", fontsize=18, weight="bold")
    fig.text(
        0.055,
        0.845,
        "Trained ball transformer  ·  Simulated positions  ·  0.20 s ahead",
        fontsize=11,
    )
    ax.set(
        xlim=(450, 1320),
        ylim=(790, 440),
        xlabel="Distance from left edge (pixels)",
        ylabel="From top edge (pixels)",
        aspect="equal",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="both", color="0.89", linewidth=0.6)
    cmap = plt.get_cmap("viridis")
    scale = Normalize(0.0, (N_MARKS - 1) * HORIZON_S)
    trail = LineCollection([], cmap=cmap, norm=scale, linewidths=2.0, zorder=2)
    ax.add_collection(trail)
    marks = ax.scatter(
        [], [], c=[], cmap=cmap, norm=scale, s=34, edgecolors="0.17", linewidths=0.65, zorder=3
    )
    bar = fig.colorbar(
        marks,
        cax=fig.add_axes([0.838, 0.32, 0.019, 0.39]),
        ticks=np.linspace(scale.vmin, scale.vmax, 5),
    )
    bar.set_label("Observation time (s)", fontsize=10, labelpad=6)
    bar.ax.tick_params(labelsize=9)
    observed = Line2D(
        [],
        [],
        marker="o",
        color=cmap(0.5),
        markeredgecolor="0.17",
        markeredgewidth=0.65,
        lw=2,
        ms=5.5,
        label="Observed ball",
    )
    (previous,) = ax.plot(
        [], [], "x", color="0.22", ms=8, mew=1.6, zorder=4, label="Previous forecast"
    )
    (gap,) = ax.plot([], [], ":", color="0.35", lw=1.1)
    (forecast,) = ax.plot(
        [], [], "s", color="black", mfc="white", ms=8, mew=1.7, zorder=5, label="Next forecast"
    )
    fig.legend(
        handles=[observed, previous, forecast],
        loc="lower left",
        bbox_to_anchor=(0.045, 0.02),
        frameon=False,
        ncols=3,
        fontsize=10,
    )
    status = fig.text(0.055, 0.12, "", fontsize=11, weight="bold")
    log = csv.writer(sys.stdout, lineterminator="\n")
    log.writerow(
        [
            "time_s",
            "observed_x_px",
            "observed_y_px",
            "forecast_for_s",
            "forecast_x_px",
            "forecast_y_px",
            "previous_error_px",
        ]
    )

    try:
        with video_writer(fig, record) as writer:
            if writer is None:
                plt.show(block=False)
            history = []
            pixels = []
            last_prediction = None
            for t, x, y in stream_positions():
                history.append((t, x / IMAGE_SIZE[0], y / IMAGE_SIZE[1]))
                pixels.append((x, y))
                # A fixed time scale makes a mark keep the same colour on every later frame.
                points = np.asarray(pixels)
                times = np.asarray([row[0] for row in history])
                marks.set_offsets(points)
                marks.set_array(times)
                trail.set_segments(np.stack((points[:-1], points[1:]), axis=1))
                trail.set_array((times[:-1] + times[1:]) / 2)
                error = None
                if last_prediction is not None:
                    previous.set_data([last_prediction[0]], [last_prediction[1]])
                    gap.set_data([last_prediction[0], x], [last_prediction[1], y])
                    error = float(np.linalg.norm(last_prediction - (x, y)))

                xy = model.predict(t, history, IMAGE_SIZE)
                row = [f"{t:.2f}", f"{x:.2f}", f"{y:.2f}"]
                if xy is None:
                    status.set_text(f"{t:.2f} s     Collecting the first second of observations")
                    row.extend(["", "", ""])
                else:
                    last_prediction = xy * IMAGE_SIZE
                    forecast.set_data([last_prediction[0]], [last_prediction[1]])
                    next_t = t + HORIZON_S
                    message = f"{t:.2f} s     Forecast for {next_t:.2f} s"
                    if error is not None:
                        message += f"     |     Last miss {error:.1f} pixels"
                    status.set_text(message)
                    row.extend([f"{next_t:.2f}", *(f"{value:.2f}" for value in last_prediction)])
                row.append("" if error is None else f"{error:.2f}")
                log.writerow(row)
                sys.stdout.flush()
                if writer:
                    writer.grab_frame()
                elif plt.fignum_exists(fig.number):
                    plt.pause(1 / UPDATES_PER_SECOND)
                else:
                    break
    finally:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Play the streaming ball forecast.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("outputs/pretrained/model-v1"),
        help="Extracted model-v1 archive, M2 run, or full benchmark run (first seed)",
    )
    parser.add_argument(
        "--record", type=Path, metavar="CLIP.mp4", help="Record the same live updates to an MP4"
    )
    args = parser.parse_args()
    if not (args.model / "config.yaml").is_file():
        parser.error("Get the release checkpoint first. See docs/pretrained-model.md.")
    model = load_short_horizon(args.model)
    if model is None:
        parser.error("The release checkpoint needs MLX on an Apple Silicon Mac with Metal access.")
    run(model, args.record)


if __name__ == "__main__":
    main()
