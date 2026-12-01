# Plot one held-out synthetic flight from its saved observations, predictions and simulator truth.
"""Run without arguments to draw the published CSV, or use --from-run to repeat extraction."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

HERE = Path(__file__).resolve().parent
CSV = HERE / "flight.csv"
SOURCE = HERE / "source.json"
INK = "#18232e"
MUTED = "#4e5c66"
ORIGIN = ["x", "y", "z"]


def extract(run):
    run = run.resolve()
    config = yaml.safe_load((run / "config.yaml").read_text())
    if config["experiment"] != "m1_synthetic":
        raise ValueError("Use a complete M1 synthetic training run.")
    samples = pd.read_csv(run / "data/example_windows.csv")
    # Use the smallest saved example's index, before reading any forecast errors.
    window = int(samples.window.min())
    rows = samples[samples.window == window]
    past = rows[rows.series == "observed prefix"].set_index("t_rel_s")
    future = rows[rows.series == "future truth (revealed later)"].set_index("t_rel_s")
    seed = config["model_seeds"][0]
    with np.load(run / "data/predictions_nominal.npz", allow_pickle=False) as archive:
        flight = int(archive["traj_id"][window])
        if flight not in json.loads((run / "splits.json").read_text())["test"]:
            raise ValueError("The example must belong to a held-out flight.")
        truth = archive["truth"][window]
        prediction = archive[f"transformer__seed{seed}"][window]
    # The CSV carries the original times and noisy observations. The archive retains
    # full precision for the future positions. Verify both describe the same window.
    saved_prediction = rows[rows.series == "transformer"].set_index("t_rel_s")
    np.testing.assert_array_equal(future.index, saved_prediction.index)
    np.testing.assert_allclose(future[ORIGIN], truth, atol=0.000051, rtol=0)
    np.testing.assert_allclose(saved_prediction[ORIGIN], prediction, atol=0.000051, rtol=0)
    records = pd.concat(
        [
            past[ORIGIN].add_prefix("seen_"),
            pd.DataFrame(truth, index=future.index, columns=ORIGIN).add_prefix("truth_"),
            pd.DataFrame(prediction, index=future.index, columns=ORIGIN).add_prefix("forecast_"),
        ],
        axis=1,
    )
    records.sort_index().to_csv(CSV, index_label="time_s", float_format="%.9f")
    sources = [
        "config.yaml",
        "splits.json",
        "data/example_windows.csv",
        "data/predictions_nominal.npz",
    ]
    checkpoint = sorted((run / "checkpoints").glob(f"transformer_seed{seed}.*"))
    if len(checkpoint) != 1:
        raise ValueError("Expected one saved transformer checkpoint for the selected seed.")
    sources.append(str(checkpoint[0].relative_to(run)))
    provenance = {
        "experiment": config["experiment"],
        "run": run.name,
        "data_seed": config["seed"],
        "model_seed": seed,
        "backend": config["train"]["backend"],
        "flight": flight,
        "window": window,
        "condition": "nominal test",
        "frames_per_second": config["fps"],
        "prefix_s": config["window"]["prefix_s"],
        "units": "metres and seconds relative to cutoff",
        "selection": "Smallest window index in the run's saved example_windows.csv, before reading errors.",
        "source_sha256": {
            name: hashlib.sha256((run / name).read_bytes()).hexdigest() for name in sources
        },
    }
    SOURCE.write_text(json.dumps(provenance, indent=2) + "\n")


def canvas(title, subtitle, size):
    fig = Figure(figsize=size, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(
        0.055,
        0.96,
        "SYNTHETIC   /   HELD-OUT FLIGHT",
        color=MUTED,
        weight="bold",
        fontsize=10,
        va="top",
    )
    fig.text(0.055, 0.905, title, fontsize=24, weight="bold", color=INK, va="top")
    fig.text(0.055, 0.818, subtitle, fontsize=12.4, color=MUTED, va="top")
    return fig


def save(fig, stem):
    for extension in ["png", "pdf"]:
        fig.savefig(HERE / f"{stem}.{extension}", dpi=180, facecolor="white")


def court_axes(ax):
    # The origin is the centre of the net on the court. Draw singles markings at z=0.
    half_length, half_width = 11.885, 4.115
    floor = [
        [
            (-half_length, -half_width, 0),
            (half_length, -half_width, 0),
            (half_length, half_width, 0),
            (-half_length, half_width, 0),
        ]
    ]
    ax.add_collection3d(Poly3DCollection(floor, facecolors="#e5eeeb", edgecolors="none", zorder=0))
    for y in (-half_width, half_width):
        ax.plot([-half_length, half_length], [y, y], [0, 0], c="#739088", lw=1, zorder=1)
    for x in (-half_length, -6.4, 6.4, half_length):
        ax.plot([x, x], [-half_width, half_width], [0, 0], c="#8ba098", lw=1, zorder=1)
    ax.plot([-6.4, 6.4], [0, 0], [0, 0], c="#8ba098", lw=1, zorder=1)
    ax.plot([0, 0], [-half_width, half_width], [0, 0], c="#294f48", lw=2, zorder=1)
    ax.text(
        0,
        -half_width - 0.52,
        0.0,
        "Net",
        ha="center",
        va="top",
        color="#34574a",
        fontsize=10,
        zorder=4,
    )
    ax.set(
        xlim=(-12.5, 12.5),
        ylim=(-5, 5),
        zlim=(0, 4.5),
        xticks=[-10, -5, 0, 5, 10],
        yticks=[-4, 0, 4],
        zticks=[0, 2, 4],
    )
    ax.set_ylabel("Across court (m)", labelpad=3)
    ax.set_zlabel("Height (m)", labelpad=3)
    ax.tick_params(labelsize=9, pad=0)
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.pane.fill = False
        axis.pane.set_edgecolor("white")
        axis.line.set_color("#86928d")
    ax.grid(False)
    ax.view_init(elev=19, azim=-110)
    ax.set_proj_type("ortho")
    ax.set_box_aspect((25, 10, 4.5), zoom=1.84)


def draw_flight(frame, metadata):
    past = frame[frame.index <= 0].dropna(subset=["seen_x"])
    future = frame[frame.index > 0]
    obs = past[["seen_" + a for a in ORIGIN]].to_numpy()
    pred = future[["forecast_" + a for a in ORIGIN]].to_numpy()
    truth = future[["truth_" + a for a in ORIGIN]].to_numpy()
    fig = canvas(
        "Where does the ball go next?",
        "A transformer uses the last 0.4 seconds to forecast the next half-second.",
        (10, 6.15),
    )
    ax = fig.add_axes([0.02, 0.205, 0.95, 0.615], projection="3d", computed_zorder=False)
    court_axes(ax)
    fig.text(0.54, 0.268, "Along court (m)", ha="center", fontsize=10, color=INK)
    scale = Normalize(0, future.index[-1])
    # Floor projections let the reader see the ball's height in the oblique view.
    floor_path = np.vstack((obs, truth))
    ax.plot(
        floor_path[:, 0],
        floor_path[:, 1],
        np.zeros(len(floor_path)),
        color="#95a8a1",
        lw=1,
        linestyle=":",
        zorder=2,
    )
    for x, y, z in [obs[0], obs[-1], truth[-1]]:
        ax.plot([x, x], [y, y], [0, z], ls=(0, (1, 2)), color="#859b93", lw=1, zorder=2)
    ax.plot(*truth.T, color="#1c2832", lw=2.2, zorder=3)
    ax.scatter(
        *obs.T,
        marker="o",
        s=25,
        color="#71828c",
        edgecolors="white",
        linewidths=0.5,
        depthshade=False,
        zorder=5,
    )
    ax.scatter(
        *pred.T,
        marker="o",
        s=32,
        c=future.index,
        cmap="viridis",
        norm=scale,
        edgecolors="#222a30",
        linewidths=0.45,
        depthshade=False,
        zorder=6,
    )
    if past.index[-1] == 0:
        ax.scatter(
            *obs[-1],
            marker="D",
            color="white",
            edgecolors=INK,
            linewidths=1.2,
            s=56,
            depthshade=False,
            zorder=7,
        )
    # mplot3d projects a long, narrow court beyond its square Axes box.
    for artist in [*ax.lines, *ax.collections, *ax.texts]:
        artist.set_clip_on(False)
    marks = [
        Line2D([], [], marker="o", ls="none", color="#71828c", label="Observed ball"),
        Line2D([], [], marker="D", ls="none", mec=INK, mfc="white", label="At cutoff"),
        Line2D([], [], color=INK, lw=2, label="Simulated truth"),
    ]
    fig.legend(
        handles=marks,
        loc="center left",
        bbox_to_anchor=(0.048, 0.146),
        ncol=3,
        columnspacing=1.1,
        handlelength=1.3,
        frameon=False,
        fontsize=10.3,
    )
    cax = fig.add_axes([0.635, 0.145, 0.292, 0.019])
    bar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=scale, cmap="viridis"),
        cax=cax,
        orientation="horizontal",
        ticks=[0, 0.25, 0.5],
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=9, length=2)
    cax.set_title("Forecast dots · seconds after cutoff", fontsize=10.4, pad=5)
    fig.text(
        0.055,
        0.045,
        f"Flight {metadata['flight']}   ·   Transformer seed {metadata['model_seed']}   ·   "
        f"{len(past)} observed positions   ·   {len(future)} future times",
        fontsize=10,
        color=MUTED,
    )
    save(fig, "flight-3d")


def draw_errors(frame, metadata):
    future = frame[frame.index > 0]
    errors = np.stack(
        [(future["forecast_" + a] - future["truth_" + a]).to_numpy() * 100 for a in ORIGIN]
    )
    limit = max(5, np.ceil(abs(errors).max() / 5) * 5)
    scale = Normalize(-limit, limit)
    fig = canvas(
        "In which direction did it miss?",
        "Each cell shows the forecast position minus the true position, in centimetres.",
        (10, 5.2),
    )
    ax = fig.add_axes([0.18, 0.435, 0.61, 0.26])
    dt = 1 / metadata["frames_per_second"]
    t = future.index.to_numpy()
    ax.imshow(
        errors,
        cmap="coolwarm",
        norm=scale,
        interpolation="nearest",
        aspect="auto",
        extent=[t[0] - dt / 2, t[-1] + dt / 2, 2.5, -0.5],
    )
    ax.set_yticks([0, 1, 2], ["Along court", "Across court", "Height"])
    ax.set_xticks([0.02, 0.10, 0.20, 0.30, 0.40, 0.50])
    ax.set_xlabel("Seconds after cutoff", labelpad=6)
    ax.tick_params(axis="y", length=0, pad=9)
    ax.tick_params(axis="x", length=3)
    for y in (0.5, 1.5):
        ax.axhline(y, color="white", linewidth=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.text(1.03, 1.065, "At 0.50 s", transform=ax.transAxes, fontsize=10, color=MUTED)
    for i in range(3):
        ax.text(
            1.03,
            1 - (i + 0.5) / 3,
            f"{errors[i, -1]:+.1f} cm",
            transform=ax.transAxes,
            fontsize=11.5,
            weight="bold",
            color=INK,
            va="center",
        )
    cax = fig.add_axes([0.285, 0.214, 0.43, 0.032])
    bar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=scale, cmap="coolwarm"),
        cax=cax,
        orientation="horizontal",
        ticks=[-limit, 0, limit],
    )
    bar.outline.set_visible(False)
    bar.ax.set_xticklabels([f"−{limit:g} cm", "0", f"+{limit:g} cm"])
    bar.ax.tick_params(length=2, labelsize=10)
    fig.text(
        0.055,
        0.053,
        f"Flight {metadata['flight']}   ·   Blue falls below the true coordinate. "
        "Red goes above it. Pale cells are near zero.",
        color=MUTED,
        fontsize=10.5,
    )
    save(fig, "signed-errors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-run", type=Path, help="extract coordinates from a saved M1 run before drawing"
    )
    args = parser.parse_args()
    if args.from_run:
        extract(args.from_run)
    frame = pd.read_csv(CSV, index_col="time_s")
    metadata = json.loads(SOURCE.read_text())
    with mpl.rc_context(
        {
            "font.family": "DejaVu Sans",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "pdf.fonttype": 42,
        }
    ):
        draw_flight(frame, metadata)
        draw_errors(frame, metadata)


if __name__ == "__main__":
    main()
