# Draw single-column figures from the released ball forecaster's logs and one test window.
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

from rogernet.config import load_yaml, project_root
from rogernet.plotting.publication import PRINT_STYLE, heading, save_pair

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def draw_loss(folder: Path, rows: list[dict], info: dict) -> None:
    # Epoch numbers in the training logger start at zero.
    epochs = np.array([int(row["epoch"]) + 1 for row in rows])
    train = np.array([float(row["train_loss_mean"]) for row in rows])
    val = np.array([float(row["val_loss"]) for row in rows])
    chosen = info["selected_epoch_index"]
    if not np.array_equal(epochs, np.arange(1, len(rows) + 1)) or not np.isclose(
        val[chosen], info["best_validation_loss"], rtol=1e-5
    ):
        raise ValueError("The epoch log disagrees with the saved checkpoint summary.")

    fig, ax = plt.subplots(figsize=(3.5, 3.05))
    fig.subplots_adjust(left=0.16, right=0.96, bottom=0.18, top=0.805)
    heading(fig, "How did forecast loss change?", "Real ball marks  ·  0.2 s and 0.5 s ahead")
    ax.plot(epochs, train, color="0.12", lw=1.3, label="Training")
    ax.plot(epochs, val, color="0.33", lw=1, ls="--", marker="o", ms=2.2, label="Validation")
    ax.plot(epochs[chosen], val[chosen], marker="s", ms=5, mec="black", mfc="white", zorder=3)
    ax.legend(loc="upper right", fontsize=9.5, handlelength=2.0)
    ax.annotate(
        f"Selected epoch {epochs[chosen]}",
        (epochs[chosen], val[chosen]),
        xytext=(-8, 40),
        textcoords="offset points",
        ha="right",
        arrowprops={"arrowstyle": "-", "lw": 0.65, "shrinkB": 3},
    )
    ax.set(xlabel="Training epoch", ylabel="Mean squared error (unitless)")
    ticks = [1, *range(5, int(epochs[-1]), 5), epochs[-1]]
    ax.set_xticks(np.unique(ticks))
    ax.grid(axis="y", linewidth=0.4, color="0.85")
    ax.set_axisbelow(True)
    save_pair(fig, folder, "training-loss")


def draw_forecast(folder: Path, sample: dict) -> None:
    past = np.array(sample["visible_inputs_xy_px"])
    forecast = np.array(sample["predictions_xy_px"])
    later = np.array(sample["scoring_labels_xy_px"])

    reference = np.asarray(sample.get("reference_predictions_xy_px", []), dtype=float).reshape(
        -1, 2
    )
    paired = bool(len(reference))
    fig, ax = plt.subplots(figsize=(3.5, 4.1 if paired else 3.65))
    fig.subplots_adjust(left=0.18, right=0.96, bottom=0.235 if paired else 0.205, top=0.814)
    heading(fig, "Where did the ball appear?", f"Real test clip  ·  {sample['clip_id']}")
    ax.plot(*past.T, "o-", color="0.15", lw=0.7, ms=3.6, label="Past mark", zorder=3)
    if paired:
        ax.plot(
            *reference.T,
            "^",
            mfc="0.55",
            mec="0.25",
            ms=4.8,
            label=sample["reference_model"],
            zorder=3,
        )
    ax.plot(
        *forecast.T,
        "s",
        mfc="white",
        mec="black",
        ms=5,
        label=sample.get("model", "Forecast"),
        zorder=4,
    )
    ax.plot(*later.T, "x", color="black", mew=1.2, ms=6.1, label="Later mark", zorder=4)
    # Start each time label left of every symbol in that horizon's cluster.
    label_x = (
        np.minimum.reduce([forecast[:, 0], reference[:, 0], later[:, 0]])
        if paired
        else forecast[:, 0]
    )
    for horizon, point, label, x in zip(
        sample["horizons_s"], forecast, later, label_x, strict=True
    ):
        ax.plot(*np.stack([point, label]).T, ls=":", lw=1.1, color="0.2")
        ax.annotate(
            f"+{horizon:.1f} s",
            (x, point[1]),
            xytext=(-6, 0),
            ha="right",
            va="center",
            textcoords="offset points",
        )
    ax.annotate("Last input", past[-1], xytext=(6, 0), va="center", textcoords="offset points")

    # Image y grows downwards. Equal scales make the dotted distances meaningful in pixels.
    points = np.vstack((past, forecast, later, reference))
    low, high = points.min(axis=0), points.max(axis=0)
    ax.set_xlim(low[0] - 115, high[0] + 65)
    ax.set_ylim(high[1] + 40, low[1] - 35)
    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax.set(xlabel="Horizontal image position (px)", ylabel="Vertical image position (px)")
    fig.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncols=2 if paired else 3,
        fontsize=9.5,
        handlelength=1.25,
        handletextpad=0.3,
        columnspacing=1.2,
    )
    save_pair(fig, folder, "heldout-ball-forecast")


# --- Export the small public record from a full, local experiment ---
def select_sample(
    run: Path,
    splits: dict,
    *,
    archive_name: str = "data/test_predictions.npz",
    prediction_key: str = "transformer",
    reference_key: str | None = None,
) -> dict:
    with np.load(run / archive_name) as data:
        candidates = np.flatnonzero(data["future_mask"].all(axis=1))
        if not len(candidates):
            raise ValueError("No test window has a visible label near both forecast times.")
        # The earlier published example selected by clip name and time, independent of error.
        order = np.lexsort((data["t0"][candidates], data["clip_id"][candidates]))
        row = candidates[order[0]]
        match = str(data["match_id"][row])
        if match not in splits["test"] or match in splits["train"] or match in splits["val"]:
            raise ValueError("The selected match must occur exclusively in the test split.")
        visible = data["prefix_mask"][row]
        sample = {
            "clip_id": str(data["clip_id"][row]),
            "match_id": match,
            "test_row_index": int(row),
            "windows_with_both_labels": len(candidates),
            "cutoff_s": float(data["t0"][row]),
            "visible_inputs_s_from_cutoff": data["prefix_t"][row, visible].tolist(),
            "visible_inputs_xy_px": data["prefix_obs"][row, visible].tolist(),
            "horizons_s": data["nominal_horizons_s"].tolist(),
            "predictions_xy_px": data[prediction_key][row].tolist(),
            "scoring_labels_s_from_cutoff": data["future_t"][row].tolist(),
            "scoring_labels_xy_px": data["future_true"][row].tolist(),
        }
        if reference_key:
            sample["reference_predictions_xy_px"] = data[reference_key][row].tolist()
        return sample


def export_data(run: Path, folder: Path) -> None:
    config = load_yaml(run / "config.yaml")
    metrics = json.loads((run / "metrics.json").read_text())
    provenance = json.loads((run / "data/provenance.json").read_text())
    if (
        config["experiment"] != "m2_racketvision"
        or metrics["evaluation_split"] != "test"
        or config["window"]["horizons_s"] != [0.2, 0.5]
        or config["train"]["backend"] != "mlx"
        or provenance["source"] != "racketvision-tennis"
        or any(config.get(k) for k in ("racket_ablation", "cross_attention", "image_position"))
    ):
        raise ValueError("Expected the short-horizon, ball-only RacketVision MLX experiment.")
    splits = json.loads((run / "splits.json").read_text())
    summary = json.loads((run / "training_summary.json").read_text())
    model = next(entry for entry in summary if entry["name"] == "transformer")
    sources = (
        "logs/transformer_epochs.csv",
        "data/test_predictions.npz",
        "checkpoints/transformer.safetensors",
    )
    info = {
        "run": run.resolve().name,
        "source": provenance["source"],
        "revision": provenance["revision"],
        "seed": metrics["seed"],
        "selected_epoch_index": model["best_epoch"],
        "best_validation_loss": model["best_val_loss"],
        "counts": metrics["counts"],
        "sha256": {file: hashlib.sha256((run / file).read_bytes()).hexdigest() for file in sources},
        "sample": select_sample(run, splits),
    }
    folder.mkdir(parents=True, exist_ok=True)
    # Keep every logged value and normalize CSV line endings for Git.
    log_file = run / "logs/transformer_epochs.csv"
    (folder / log_file.name).write_text(log_file.read_text(), newline="\n")
    (folder / "run.json").write_text(json.dumps(info, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot recorded ball forecast results.")
    parser.add_argument("--from-run", type=Path, help="Export the plot data from a local M2 run.")
    parser.add_argument("--out", type=Path, help="Directory for the PNG and PDF files.")
    args = parser.parse_args()
    if args.from_run:
        run = args.from_run.resolve()
        folder = args.out or run / "figures/publication"
        data_dir = folder / "data"
        export_data(run, data_dir)
    else:
        published = project_root() / "docs/figures"
        data_dir = published / "data"
        folder = args.out or published
    folder.mkdir(parents=True, exist_ok=True)
    info = json.loads((data_dir / "run.json").read_text())
    with (data_dir / "transformer_epochs.csv").open(newline="") as log:
        rows = list(csv.DictReader(log))
    with plt.rc_context(PRINT_STYLE):
        draw_loss(folder, rows, info)
        draw_forecast(folder, info["sample"])


if __name__ == "__main__":
    main()
