# Plot held-out RacketVision tennis forecasts from saved pixel errors and label counts.

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from rogernet.plotting import style

plt = style.plt
METHODS = {
    "training mean": ("Training mean", "#665294", "+", "-."),
    "last position": ("Last position", "#555555", "s", ":"),
    "constant velocity": ("Constant velocity", "#171717", "x", "--"),
    "GRU": ("GRU", "#B3460C", "^", "-"),
    "transformer": ("Transformer", "#164C91", "o", "-"),
    "GRU + racket": ("GRU + racket", "#B3460C", "v", "--"),
    "transformer + racket": ("Transformer + racket", "#164C91", "D", "--"),
    "transformer cross-attention control": ("Cross-attention, ball only", "#477259", "x", ":"),
    "transformer cross-attention": ("Cross-attention", "#477259", "P", "-"),
}


def _error(ax, rows, horizons) -> None:
    for name, (label, color, marker, line) in METHODS.items():
        group = {float(row["horizon_s"]): row for row in rows if row["method"] == name}
        if not group:
            continue  # Ball-only runs have no racket arms.
        means = [float(group[h]["mean_error_px"]) if group[h]["mean_error_px"] else np.nan for h in horizons]
        ax.plot(horizons, means, label=label, color=color, marker=marker, linestyle=line, markersize=5)
        for horizon in horizons:
            row = group[horizon]
            if row["ci_low_px"] and row["ci_high_px"]:
                bounds = [float(row["ci_low_px"]), float(row["ci_high_px"])]
                ax.vlines(horizon, *bounds, color=color, linewidth=1)
                ax.plot([horizon, horizon], bounds, ls="none", marker="_", color=color)
    ax.set_title("Ball forecast error", loc="left")
    ax.set_xlabel("Requested forecast horizon (s)")
    ax.set_ylabel("Mean distance error (pixels)")
    ax.set_xticks(horizons)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False, fontsize=8.5)


def _coverage(ax, rows_by_horizon) -> None:
    rows = list(rows_by_horizon.values())
    targets = [int(row["n_targets"]) for row in rows]
    totals = [int(row["n_eligible_windows"]) for row in rows]
    positions = np.arange(len(rows))
    ax.barh(positions, totals, height=0.45, color="#dddddd", label="Eligible windows")
    ax.barh(positions, targets, height=0.45, color="#164C91", label="With a human mark")
    for i, (count, total) in enumerate(zip(targets, totals, strict=True)):
        ax.annotate(f"{count:,} / {total:,}", (total, i), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=9)
    ax.set_xlim(0, max(1, *totals) * 1.37)
    ax.set_yticks(positions, [f"{float(row['horizon_s']):g} s" for row in rows])
    ax.invert_yaxis()
    ax.set_title("Human label coverage", loc="left")
    ax.set_xlabel("Held-out forecast windows")
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=9)


def _paired_plot(rows: list[dict], stem: Path, *, title: str, interpretation: str,
                 comparison: str, seed: int) -> list[Path]:
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10.8, 4.7))
    fig.subplots_adjust(left=0.20, right=0.97, bottom=0.17, top=0.73, wspace=0.16)
    finite_bounds = [abs(row[key]) for row in rows
                     for key in ("ci_low_px", "ci_high_px", "mean_delta_px") if row[key] is not None]
    extent = max([1, *finite_bounds]) * 1.19
    for ax, subset in zip(axes, ("All scored windows", "Racket visible"), strict=True):
        data = [row for row in rows if row["subset"] == subset]
        for i, row in enumerate(data):
            name = row["model"]
            _, color, marker, _ = METHODS[name]
            mean, lo, hi = (row[key] for key in ("mean_delta_px", "ci_low_px", "ci_high_px"))
            if mean is not None:
                ax.plot(mean, i, marker=marker, color=color)
            if lo is not None and hi is not None:
                ax.hlines(i, lo, hi, color=color, linewidth=1.3)
                ax.plot([lo, hi], [i, i], linestyle="none", marker="|", color=color)
        ax.set_title(subset, loc="left")
        ax.axvline(0, color="#606060", lw=1, ls=":")
        ax.set_xlim(-extent, extent)
        ax.set_ylim(len(data) - 0.5, -0.5)
        ax.set_yticks(range(len(data)), [f"{METHODS[row['model']][0]}, {row['horizon_s']:g} s" for row in data])
        ax.set_xlabel("Change in mean error (pixels)")
        ax.grid(axis="x", alpha=0.22)
        ax.set_axisbelow(True)
    style.frame(fig, title, interpretation, "real",
                f"RacketVision tennis · seed {seed} · intervals resample supplied match IDs")
    caption = (
        f"{comparison} The right panel only includes windows where at least one past racket keypoint "
        "was available to the model. Whiskers show a 95% interval from resampling the dataset's "
        f"match groups. Source data are in `data/{stem.name}.csv`."
    )
    return style.save(fig, stem, caption)


def _heldout_plot(rows: list[dict], metrics: dict, stem: Path) -> list[Path]:
    horizons = sorted({float(row["horizon_s"]) for row in rows})
    coverage = {h: next(row for row in rows if float(row["horizon_s"]) == h) for h in horizons}
    offsets = [float(row["max_abs_offset_s"]) for row in coverage.values() if row["max_abs_offset_s"]]
    tolerance_ms = float(metrics["target_tolerance_s"]) * 1000
    offset_note = f" Largest observed offset {max(offsets) * 1000:.0f} ms." if offsets else ""
    source = str(metrics["source"])
    fig, (error, counts) = plt.subplots(1, 2, figsize=(11.0, 5.2),
                                        gridspec_kw={"width_ratios": [1.08, 1]})
    fig.subplots_adjust(left=0.09, right=0.96, bottom=0.32, top=0.73, wspace=0.30)
    _error(error, rows, horizons)
    _coverage(counts, coverage)
    style.frame(fig, "Tennis-ball forecasts on held-out clips",
                "Lower mean pixel error puts the prediction closer to a human mark. "
                "The right panel shows how many windows had a human mark near each requested time.",
                "real", f"{source} · requested label tolerance ±{tolerance_ms:g} ms.{offset_note}")
    caption = (
        "# Tennis-ball forecasts on held-out clips\n\n"
        "The left panel compares the average distance between each forecast and the marked ball position in "
        "the image. Whiskers show a 95% interval based on resampling the dataset's match groups. "
        "Shorter distances indicate closer forecasts.\n\n"
        "The right panel counts all windows with a usable prefix and the subset with a visible human "
        f"mark within ±{tolerance_ms:g} milliseconds of the requested horizon. Each method is scored on "
        "the same available marks for that horizon.\n\n"
        "Source data for both panels are in `data/metrics.csv` and `metrics.json`."
    )
    return style.save(fig, stem, caption)


def plot(run_dir: Path) -> list[Path]:
    """Redraw the held-out comparison from the run's data and metadata."""
    with (run_dir / "data" / "metrics.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    metrics = json.loads((run_dir / "metrics.json").read_text())
    with plt.rc_context({"figure.facecolor": "white", "savefig.facecolor": "white"}):
        figures = run_dir / "figures"
        paths = _heldout_plot(rows, metrics, figures / "heldout_forecasts")
        if "racket_effect" in metrics:
            paths += _paired_plot(
                metrics["racket_effect"], figures / "racket_effect", seed=metrics["seed"],
                title="Effect of adding past racket positions",
                interpretation="A value below zero means lower error with racket positions.",
                comparison="Each pair starts with the same weights and sees the same ball observations. "
                "One model in each pair also receives racket keypoints from those past frames.",
            )
        if "fusion_effect" in metrics:
            paths += _paired_plot(
                metrics["fusion_effect"], figures / "fusion_effect", seed=metrics["seed"],
                title="Cross-attention compared with concatenation",
                interpretation="A value below zero means lower error with cross-attention.",
                comparison="Both transformers receive the same ball and racket labels. They differ in how "
                "they combine the inputs and in their parameter counts.",
            )
        return paths
