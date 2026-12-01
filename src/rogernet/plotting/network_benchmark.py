# Plot paired forecast errors and recorded learning curves for the tennis benchmark.
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from rogernet.config import project_root
from rogernet.plotting.publication import PRINT_STYLE, heading, save_pair
from rogernet.plotting.release_figures import draw_forecast, select_sample

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def draw_comparison(table, peers, folder):
    """Describe both horizons using the interval computed on the same clip groups."""
    current = "RogerNet v2" if "RogerNet v1" in peers else "RogerNet"
    fig, ax = plt.subplots(figsize=(3.5, 2.0 + 0.39 * len(peers)))
    fig.subplots_adjust(left=0.27, right=0.96, top=0.775, bottom=0.245)
    heading(fig, "Which network missed by less?", f"{current} error minus each network’s error")

    y = np.arange(len(peers))
    ax.axvline(0, linewidth=0.8, color="0.50", linestyle="--", zorder=0)
    for horizon, offset, marker, fill in [(0.2, -0.16, "o", "black"), (0.5, 0.16, "s", "white")]:
        subset = table.loc[horizon].loc[peers]
        mean = subset["mean_delta_px"].to_numpy()
        bounds = np.vstack([mean - subset["ci_low_px"], subset["ci_high_px"] - mean])
        ax.errorbar(
            mean,
            y + offset,
            xerr=bounds,
            fmt=marker,
            color="black",
            mfc=fill,
            markersize=4.2,
            linewidth=1.0,
            capsize=2.2,
            label=f"{horizon:.1f} s ahead",
        )
    ax.set_yticks(y, peers)
    ax.set_ylim(len(y) - 0.50, -0.50)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.set_xlabel("Difference in mean error (pixels)")
    fig.legend(
        loc="lower center", ncols=2, handlelength=1.4, columnspacing=1.2, bbox_to_anchor=(0.5, 0.01)
    )
    save_pair(fig, folder, "network-comparison")


def draw_learning_curves(epochs, networks, seed, folder):
    # Show seed 1 (the original release seed), or the first seed of a custom run.
    # Choosing one run keeps early-stopped runs from dropping out of a seed average.
    selected = epochs[epochs["seed"] == seed]
    count = len(networks)
    fig, axes = plt.subplots(
        count, 1, figsize=(3.5, 1.80 + 1.22 * count), sharex=True, sharey=True, squeeze=False
    )
    fig.subplots_adjust(
        left=0.17,
        right=0.96,
        top=1 - 0.90 / fig.get_figheight(),
        bottom=0.49 / fig.get_figheight(),
        hspace=0.58,
    )
    fig.text(0.075, 0.98, "How did forecast loss change?", va="top", size=12.5, weight="bold")
    fig.text(
        0.075,
        0.98 - 0.24 / fig.get_figheight(),
        f"Real ball marks  ·  training seed {seed}",
        va="top",
        size=9.3,
        color="0.24",
    )
    for ax, (name, label) in zip(axes[:, 0], networks.items(), strict=True):
        rows = selected[selected["method"] == name].sort_values("epoch")
        epochs_seen = rows["epoch"].to_numpy()
        if not np.array_equal(epochs_seen, np.arange(1, len(rows) + 1)) or rows.empty:
            raise ValueError(f"Expected one row per completed epoch for {name}, seed {seed}.")
        ax.plot(epochs_seen, rows["train_loss_mean"], color="0.1", lw=1.2, label="Training")
        ax.plot(
            epochs_seen,
            rows["val_loss"],
            color="0.35",
            lw=1,
            ls="--",
            marker="o",
            ms=2.3,
            label="Validation",
        )
        ax.set_title(label, loc="left", size=10, weight="bold", pad=1.5)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis="y", linewidth=0.4, color="0.85")
        ax.set_axisbelow(True)

    # Each panel ends at the last completed epoch. The shared axes keep scales identical.
    last = int(selected[selected["method"].isin(networks)]["epoch"].max())
    ax.set_xticks(np.unique([1, *range(5, last, 5), last]))
    ax.set_xlabel("Training epoch")
    fig.supylabel("Mean squared error (unitless)", x=0.020, size=10)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper right",
        bbox_to_anchor=(0.975, 1 - 0.40 / fig.get_figheight()),
        ncols=2,
        handlelength=1.8,
        columnspacing=1.4,
        fontsize=9.5,
    )
    save_pair(fig, folder, "benchmark-training-loss")


def export_forecast_example(run, seed):
    splits = json.loads((run / "splits.json").read_text())
    protocol = json.loads((run / "protocol.json").read_text())
    sample = select_sample(
        run,
        splits,
        archive_name="predictions.npz",
        prediction_key=f"RogerNet_{seed}",
        reference_key=f"RogerNet v1_{seed}",
    )
    sample.update(
        model="RogerNet v2",
        reference_model="RogerNet v1",
        seed=seed,
        run=run.resolve().name,
        source_revision=protocol["source_revision"],
    )
    (run / "forecast-example.json").write_text(json.dumps(sample, indent=2) + "\n")


@plt.rc_context(PRINT_STYLE)
def plot(folder: Path) -> None:
    table = pd.read_csv(folder / "paired.csv").set_index(["horizon_s", "comparator"])
    revised = "RogerNet v1" in table.index.get_level_values("comparator")
    peers = (
        ["RogerNet v1", "TSMixer", "iTransformer", "GRU"]
        if revised
        else ["GRU", "iTransformer", "TSMixer"]
    )
    draw_comparison(table, peers, folder)
    # Legacy benchmark folders may contain only the published paired-error table.
    if (folder / "epochs.csv").is_file():
        models = (
            {"RogerNet": "RogerNet v2", "RogerNet v1": "RogerNet v1", "TSMixer": "TSMixer"}
            if revised
            else {"RogerNet": "RogerNet v1", "TSMixer": "TSMixer"}
        )
        epochs = pd.read_csv(folder / "epochs.csv")
        seed = 1 if 1 in epochs["seed"].to_numpy() else int(epochs["seed"].min())
        draw_learning_curves(epochs, models, seed, folder)
        if revised and (folder / "predictions.npz").is_file():
            export_forecast_example(folder, seed)
    example = folder / "forecast-example.json"
    if example.is_file():
        draw_forecast(folder, json.loads(example.read_text()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw figures from measured benchmark tables.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("folder", nargs="?", type=Path, help="Folder of compact benchmark records.")
    source.add_argument(
        "--from-run", type=Path, help="Extract the example and draw figures in this run."
    )
    args = parser.parse_args()
    if args.from_run and not (args.from_run / "predictions.npz").is_file():
        parser.error("--from-run requires the saved predictions.npz")
    plot(args.from_run or args.folder or project_root() / "docs/benchmarks")
