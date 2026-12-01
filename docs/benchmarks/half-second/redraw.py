# Redraw the paired validation effects from the published aggregate CSV.
from pathlib import Path

import pandas as pd
from matplotlib.ticker import MaxNLocator

from rogernet.plotting.publication import PRINT_STYLE, plt, save_pair

root = Path(__file__).resolve().parent
effects = pd.read_csv(root / "paired_effects.csv").to_dict("records")
with plt.rc_context(PRINT_STYLE):
    fig, ax = plt.subplots(figsize=(3.5, 5.55))
    fig.subplots_adjust(left=0.11, right=0.95, top=0.85, bottom=0.18)
    fig.text(0.06, 0.97, "Which changes helped at 0.5 s?", fontweight="bold", fontsize=13, va="top")
    fig.text(0.06, 0.915, "863 validation forecasts across 38 match IDs", fontsize=9.2, va="top")
    ax.axvline(0, ls="--", lw=0.75, color="0.5", zorder=0)
    for i, row in enumerate(effects):
        y = len(effects) - 1 - i
        ax.text(
            0.006,
            y + 0.24,
            row["change"],
            transform=ax.get_yaxis_transform(),
            va="bottom",
            fontsize=9.1,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3},
        )
        ax.plot([row["ci_low"], row["ci_high"]], [y, y], color="black", linewidth=1.1)
        ax.plot(row["gain_mse"], y, "o", ms=4, color="black")
    ax.set_ylim(-0.5, len(effects) - 0.28)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel("Reduction in normalized squared error", fontsize=9.5)
    fig.text(
        0.06,
        0.07,
        "Dots give paired gains. Lines give 95% intervals\nfrom resampling entire match IDs. Right of zero is better.",
        va="top",
        fontsize=8.4,
    )
    save_pair(fig, root, "half_second_ablation")
