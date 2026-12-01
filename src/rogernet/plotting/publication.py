# Shared black-and-white style for figures that fit one journal column.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# One 3.5-inch journal column. Shapes and line patterns survive black-and-white printing.
PRINT_STYLE = {
    "font.family": "STIXGeneral",
    "font.size": 10,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
}


def save_pair(fig, folder: Path, stem: str) -> None:
    fig.savefig(folder / f"{stem}.png", dpi=360)
    fig.savefig(folder / f"{stem}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def heading(fig, title: str, detail: str) -> None:
    fig.text(0.075, 0.974, title, va="top", size=12.5, weight="bold")
    fig.text(0.075, 0.899, detail, va="top", size=9.3, color="0.24")
