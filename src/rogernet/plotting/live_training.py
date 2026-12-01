# Render an in-progress forecast and the measured training and validation losses.

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.ticker as mticker
import numpy as np

from rogernet.plotting import style

plt = style.plt

OBSERVED = "#164C91"
PREDICTED = "#B3460C"
TRUTH = "#646A72"
RACKET = "#477259"
LOSS_COLORS = {"GRU": PREDICTED, "transformer": OBSERVED, "transformer cross-attention": RACKET}


def _forecast(track, timeline, sample: Mapping[str, object]) -> None:
    past_time = np.asarray(sample["t_past"], dtype=float)
    future_time = np.asarray(sample["t_future"], dtype=float)
    truth_time = np.asarray(sample.get("t_truth", future_time), dtype=float)
    past = np.asarray(sample["past_xy"], dtype=float)
    pred = np.asarray(sample["pred_xy"], dtype=float)
    truth = np.asarray(sample["truth_xy"], dtype=float)

    track.plot(*past.T, color=OBSERVED, linewidth=1.8, marker=".", label="Visible history")
    track.plot(*pred.T, color=PREDICTED, linestyle="--", linewidth=2, marker="^", markersize=4, label="Forecast")
    if sample.get("past_racket_xy") is not None:
        racket = np.asarray(sample["past_racket_xy"], dtype=float).reshape(-1, 2)
        if np.isfinite(racket).all(axis=1).any():
            track.scatter(*racket.T, color=RACKET, alpha=0.7, marker="+", label="Past racket keypoints")
    # Human marks are sparse. Points show exactly where supervision exists.
    track.scatter(*truth.T, facecolors="none", edgecolors=TRUTH, marker="s", label="Human future marks")
    visible = np.flatnonzero(np.isfinite(past).all(axis=1))
    if visible.size:
        last = past[visible[-1]]
        track.scatter(*last, s=95, facecolors="none", edgecolors=OBSERVED, linewidths=1.5,
                      zorder=4, label="Last observed position")
    if sample.get("frame_size") is not None:
        width, height = sample["frame_size"]
        track.set_xlim(0, width)
        track.set_ylim(height, 0)
    else:
        track.invert_yaxis()
    track.set_aspect("equal", adjustable="box")
    track.legend(loc="upper right", fontsize=8)

    timeline.axvline(0, color=style.MUTED, linewidth=1.1, linestyle=":", label="Forecast starts")
    timeline.plot(past_time, past[:, 1], color=OBSERVED, linewidth=1.8, marker=".")
    timeline.plot(future_time, pred[:, 1], color=PREDICTED, linestyle="--", linewidth=2, marker="^", markersize=4)
    timeline.scatter(truth_time, truth[:, 1], facecolors="none", edgecolors=TRUTH, marker="s")
    timeline.invert_yaxis()
    timeline.legend(loc="best", fontsize=8)


def _loss(ax, history: Sequence[Mapping[str, object]]) -> None:
    for index, model in enumerate(dict.fromkeys(row["model"] for row in history)):
        rows = [row for row in history if row["model"] == model]
        epochs = [int(row["epoch"]) for row in rows]
        for key, marker, line, label in (("train_loss", ".", "--", "training"),
                                         ("val_loss", "o", "-", "validation")):
            ax.plot(epochs, [float(row[key]) for row in rows],
                    color=LOSS_COLORS.get(model, f"C{index}"), marker=marker, markersize=4, linestyle=line,
                    label=f"{model} · {label}")
    if history:
        ax.legend(loc="best", fontsize=8)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))


def _waiting(ax, message: str) -> None:
    ax.text(0.5, 0.52, message, ha="center", va="center", color=style.MUTED, transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])


def render_preview(
    output: Path,
    *,
    history: Sequence[Mapping[str, object]] = (),
    sample: Mapping[str, object] | None = None,
    status: str = "Training",
) -> Path:
    """Refresh one PNG or PDF from epoch logs and a fixed validation example.

    Sample coordinates are image pixels, with NaNs for missing observations or
    future human labels. Times are seconds relative to the forecast cutoff.
    """
    fig = plt.figure(figsize=(13.2, 7.3), facecolor="white")
    try:
        grid = fig.add_gridspec(2, 2, width_ratios=(1.28, 1),
                               left=0.06, right=0.975, bottom=0.12, top=0.78,
                               wspace=0.28, hspace=0.65)
        track = fig.add_subplot(grid[:, 0])
        timeline = fig.add_subplot(grid[0, 1])
        loss = fig.add_subplot(grid[1, 1])
        track.set(title="Validation forecast", xlabel="Image x (pixels)", ylabel="Image y (pixels)")
        timeline.set(title="Vertical position over time",
                     xlabel="Time from forecast cutoff (s)", ylabel="Image y (pixels)")
        loss.set(title="Training and validation loss", xlabel="Epoch", ylabel="Mean squared error (normalised)")
        for ax in (track, timeline, loss):
            ax.grid(alpha=0.2)
            ax.set_axisbelow(True)
        if sample is None:
            _waiting(track, "Waiting for a validation forecast")
            _waiting(timeline, "Waiting for a validation forecast")
            source = "RacketVision tennis · image coordinates"
        else:
            _forecast(track, timeline, sample)
            split = sample.get("split", "validation")
            clip = sample.get("clip", "")
            model = sample.get("model", "")
            source = " · ".join(str(item) for item in (
                "RacketVision", split, clip, model, sample.get("input_mode", "")
            ) if item)
        if history:
            _loss(loss, history)
        else:
            _waiting(loss, "Waiting for the first completed epoch")
        style.frame(fig, "Tennis-ball forecast during training",
                    "Dashed lines join predictions at the requested times. Squares show available human marks. "
                    "Validation uses separate matches.",
                    "real", f"{status}  |  {source}")
        output.parent.mkdir(parents=True, exist_ok=True)
        # The viewer only opens complete frames, even if it refreshes during a save.
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.stem}-") as staging:
            staged = Path(staging) / output.name
            fig.savefig(staged, dpi=130, facecolor="white")
            staged.replace(output)
    finally:
        plt.close(fig)
    return output
