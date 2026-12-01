# Draw paired differences between network forecasts from the published benchmark table.

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from rogernet.config import project_root
from rogernet.plotting.publication import PRINT_STYLE, heading, save_pair

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


@plt.rc_context(PRINT_STYLE)
def plot(folder: Path) -> None:
    table = pd.read_csv(folder / "paired.csv").set_index(["horizon_s", "comparator"])
    networks = ["GRU", "iTransformer", "TSMixer"]
    fig, ax = plt.subplots(figsize=(3.5, 2.95))
    fig.subplots_adjust(left=0.27, right=0.955, top=0.77, bottom=0.29)
    heading(
        fig, "How much does the network matter?", "RogerNet error minus the other network’s error"
    )
    y = np.arange(len(networks))
    ax.axvline(0, linewidth=0.8, color="0.50", linestyle="--", zorder=0)
    for horizon, offset, marker, fill in [(0.2, -0.13, "o", "black"), (0.5, 0.13, "s", "white")]:
        subset = table.loc[horizon].loc[networks]
        mean = subset["mean_delta_px"].to_numpy()
        bounds = np.vstack([mean - subset["ci_low_px"], subset["ci_high_px"] - mean])
        ax.errorbar(
            mean,
            y + offset,
            xerr=bounds,
            fmt=marker,
            color="black",
            mfc=fill,
            markersize=4.1,
            linewidth=1,
            capsize=2.2,
            label=f"{horizon:.1f} s ahead",
        )
    ax.set_yticks(y, networks)
    ax.set_ylim(len(y) - 0.55, -0.5)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.set_xlabel("Difference in mean error (pixels)")
    fig.legend(
        loc="lower center",
        ncols=2,
        handlelength=1.4,
        columnspacing=1.2,
        bbox_to_anchor=(0.5, 0.015),
    )
    save_pair(fig, folder, "network-comparison")


if __name__ == "__main__":
    plot(project_root() / "docs/benchmarks")
