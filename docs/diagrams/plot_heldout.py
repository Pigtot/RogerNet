# Plot one held-out M2 ball forecast using the saved model outputs and manual marks.
# Selection uses label availability, clip ID and cutoff time only. No footage is read.
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

OUT = Path(__file__).resolve().parent
RUN = OUT.parents[1] / "runs/m2_racketvision/20261130-234523-591320_seed1"


def plot(run):
    splits = json.loads((run / "splits.json").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    config = yaml.safe_load((run / "config.yaml").read_text())
    provenance = json.loads((run / "data/provenance.json").read_text())
    expected_window = {
        "prefix_s": 1.0,
        "stride_s": 0.12,
        "min_visible": 2,
        "max_prefix_labels": 8,
        "horizons_s": [0.2, 0.5],
        "target_tolerance_s": 0.06,
    }
    if (
        config["experiment"] != "m2_racketvision"
        or config["seed"] != 1
        or metrics["seed"] != 1
        or metrics["evaluation_split"] != "test"
        or config["train"]["backend"] != "mlx"
        or config["window"] != expected_window
        or any(config.get(k) for k in ("racket_ablation", "cross_attention", "image_position"))
        or provenance["revision"] != "85157ca21faa2abca96d837dd2b963738029bcc8"
        or provenance["source"] != "racketvision-tennis"
        or provenance["image_shape_hw"] != [1080, 1920]
    ):
        raise ValueError("Expected the released M2 ball-only MLX protocol and seed-1 test split.")

    with np.load(run / "data/test_predictions.npz") as archive:
        if not np.array_equal(archive["nominal_horizons_s"], expected_window["horizons_s"]):
            raise ValueError("Forecast horizons differ from the saved M2 window settings.")
        candidates = np.flatnonzero(archive["future_mask"].all(axis=1))
        if not len(candidates):
            raise ValueError("The test split has no window with both requested horizons labeled.")
        clip_ids, cutoffs = archive["clip_id"], archive["t0"]
        # Within the alphabetically first supported clip, pick its earliest supported cutoff.
        i = candidates[np.lexsort((cutoffs[candidates], clip_ids[candidates]))[0]]
        match, clip, cutoff = archive["match_id"][i], clip_ids[i], cutoffs[i]
        if match not in splits["test"] or match in splits["train"] or match in splits["val"]:
            raise ValueError("Selected match must belong exclusively to the test split.")
        visible = archive["prefix_mask"][i]
        past = archive["prefix_obs"][i, visible]
        forecast, later = archive["transformer"][i], archive["future_true"][i]
        horizons, label_times = archive["nominal_horizons_s"], archive["future_t"][i]

    style = {
        "font.family": "STIXGeneral",
        "font.size": 10,
        "axes.linewidth": 0.65,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "pdf.fonttype": 42,
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(3.5, 3.5), facecolor="white")
        fig.subplots_adjust(left=0.14, right=0.94, top=0.89, bottom=0.205)
        ax.set_title("Held-out RacketVision forecast", weight="bold", fontsize=12, pad=7)

        (observed,) = ax.plot(
            *past.T, "o-", color="0.17", lw=0.7, ms=3.6, label="Past label", zorder=3
        )
        (predicted,) = ax.plot(
            *forecast.T,
            ls="none",
            marker="s",
            mfc="white",
            mec="black",
            mew=1.1,
            ms=5.1,
            label="Forecast",
            zorder=4,
        )
        (measured,) = ax.plot(
            *later.T,
            ls="none",
            marker="x",
            color="black",
            mew=1.25,
            ms=6.2,
            label="Later label",
            zorder=4,
        )
        for horizon, point, truth in zip(horizons, forecast, later, strict=True):
            ax.plot(*np.stack([point, truth]).T, ls=":", lw=0.95, color="0.20", zorder=2)
            ax.annotate(
                f"+{horizon:.1f} s",
                point,
                xytext=(-6, -1),
                ha="right",
                va="center",
                textcoords="offset points",
            )
        ax.annotate("Last input", past[-1], xytext=(6, 0), va="center", textcoords="offset points")

        # Image y increases downwards. Equal scaling keeps a pixel equally long in either axis.
        points = np.vstack((past, forecast, later))
        low, high = points.min(axis=0), points.max(axis=0)
        ax.set_xlim(low[0] - 115, high[0] + 65)
        ax.set_ylim(high[1] + 40, low[1] - 35)
        ax.set_aspect("equal")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        ax.set_xlabel("Horizontal image position (px)")
        ax.set_ylabel("Vertical image position (px)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=3, width=0.65, pad=3)
        fig.legend(
            handles=[observed, predicted, measured],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.012),
            frameon=False,
            ncols=3,
            fontsize=9.5,
            handlelength=1.25,
            handletextpad=0.35,
            columnspacing=1.25,
        )
        fig.savefig(OUT / "heldout-ball-forecast.png", dpi=720)
        fig.savefig(OUT / "heldout-ball-forecast.pdf", metadata={"CreationDate": None})
        plt.close(fig)

    print(f"{clip} | cutoff {cutoff:.2f} s | {len(past)} past labels | test row {i}")
    for horizon, time, error in zip(
        horizons, label_times, np.linalg.norm(forecast - later, axis=1), strict=True
    ):
        print(f"forecast +{horizon:.2f} s | label +{time:.2f} s | error {error:.1f} px")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw a held-out RacketVision ball forecast.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=RUN,
        help="M2 seed-1 ball-only run containing data/test_predictions.npz",
    )
    plot(parser.parse_args().run_dir)
