# ------------------------------------------------------------
# style.py — one consistent look for every static figure (PNG + PDF).
#
# House style (matches the teaching figures the user supplied):
#   * bold title = the QUESTION the figure answers, grey subtitle = how to read it
#   * footer line = data label (REAL DATA / SYNTHETIC / CONCEPT / UNCALIBRATED)
#     + colour meaning, so the figure never relies on colour alone
#   * coolwarm for signed values (centred at 0) and low→high losses
# Every figure is saved as PNG + PDF together with a caption .md and the
# numbers behind it (.csv/.json), so it can be re-drawn and checked.
# ------------------------------------------------------------

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write files, never open windows
import matplotlib.pyplot as plt

LABELS = {
    "real": "REAL DATA",
    "synthetic": "SYNTHETIC EXPERIMENT",
    "concept": "CONCEPT ILLUSTRATION",
    "uncalibrated": "UNCALIBRATED SCENARIO",
}

INK = "#1f2733"
MUTED = "#5b6472"
PAPER = "#fcfcfa"


def apply() -> None:
    plt.rcParams.update({
        "figure.facecolor": PAPER,
        "axes.facecolor": "white",
        "axes.edgecolor": "#9aa3ad",
        "axes.labelcolor": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "xtick.color": INK,
        "ytick.color": INK,
        "font.size": 10,
        "savefig.dpi": 150,
        "savefig.facecolor": PAPER,
    })


def frame(fig, title: str, subtitle: str, label: str, footer: str = "") -> None:
    """Add question-title, how-to-read subtitle and a data-label footer to a figure."""
    # positions in INCHES from the top/bottom edge, so short and tall figures both work
    h = fig.get_size_inches()[1]
    fig.text(0.012, 1 - 0.12 / h, title, ha="left", va="top", fontsize=16, weight="bold", color=INK)
    fig.text(0.012, 1 - 0.46 / h, subtitle, ha="left", va="top", fontsize=10.5, color=MUTED, wrap=True)
    foot = LABELS.get(label, label) + (f"  |  {footer}" if footer else "")
    fig.text(0.012, 0.08 / h, foot, ha="left", va="bottom", fontsize=8.5, color=MUTED, wrap=True)


def save(fig, out_stem: Path, caption: str) -> list[Path]:
    """Write <stem>.png, <stem>.pdf and <stem>.caption.md (the plain-language explanation)."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [out_stem.with_suffix(".png"), out_stem.with_suffix(".pdf")]
    for p in paths:
        fig.savefig(p)
    cap = out_stem.with_name(out_stem.name + ".caption.md")
    cap.write_text(caption.strip() + "\n")
    plt.close(fig)
    return paths + [cap]
