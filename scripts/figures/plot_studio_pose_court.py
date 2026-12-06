# Draw held and later poses at their original camera positions over the calibrated singles court.
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from plot_studio_poses import LIMBS

from rogernet.plotting.style import apply, save


def render(record, court, output):
    if (
        record["movie"] != court["movie"]
        or record["forecast"]["seconds"] != record["later"]["seconds"]
    ):
        raise ValueError("The court and both poses must refer to the same shot and target.")
    apply()
    size = np.array([record["width"], record["height"]])
    fig = plt.figure(figsize=(5.5, 4.8), facecolor="white")
    fig.text(0.055, 0.945, "Where did the players finish?", fontsize=16, weight="bold", va="top")
    fig.text(
        0.055,
        0.872,
        f"Murray–Daniel, Doha   ·   Forecast at {record['observed']['seconds']:.2f} s, checked at {record['later']['seconds']:.2f} s",
        fontsize=9.7,
    )
    ax = fig.add_axes([0.04, 0.22, 0.92, 0.54])
    ax.set(xlim=(0, size[0]), ylim=(size[1], 0), aspect="equal")
    ax.axis("off")
    for line in court["courtLines"]:
        ax.plot(*np.asarray(line).T, lw=0.85, color="0.68", zorder=0)
    handles = [
        Line2D([], [], color="0.10", lw=1.6, ls=(0, (2.4, 1.4)), label="Forecast"),
        Line2D([], [], color="0.10", lw=1.6, label="Measured later"),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.044, 0.855),
        frameon=False,
        ncol=2,
        handlelength=2.4,
        columnspacing=2.2,
        fontsize=9,
    )
    rows = {}
    for side in ("far", "near"):
        predicted, measured = (
            {k: np.array(v) * size for k, v in record[t][side].items()}
            for t in ("forecast", "later")
        )
        common = sorted(predicted.keys() & measured.keys())
        if not common:
            raise ValueError(f"No paired {side}-player joints.")
        for points, style in [(predicted, (0, (2.4, 1.4))), (measured, "-")]:
            for a, b in LIMBS:
                if a in points and b in points:
                    ax.plot(
                        *np.vstack([points[a], points[b]]).T,
                        color="0.10",
                        ls=style,
                        lw=1.2,
                        solid_capstyle="round",
                        dash_capstyle="butt",
                    )
        chest = measured.get("root", np.mean([measured[k] for k in common], axis=0))
        ax.annotate(
            f"{side.capitalize()} player",
            xy=chest,
            xytext=(1355 if side == "far" else 255, 80 if side == "far" else 790),
            ha="center",
            va="center",
            fontsize=8.7,
            weight="bold",
            arrowprops={"arrowstyle": "-", "color": "0.35", "lw": 0.7, "shrinkB": 4},
            bbox={"pad": 1.5, "facecolor": "white", "edgecolor": "none"},
        )
        rows[side] = (
            float(np.mean([np.linalg.norm(predicted[k] - measured[k]) for k in common])),
            len(common),
        )
    fig.text(0.055, 0.152, "Mean distance to the later joints", fontsize=10.8, weight="bold")
    fig.text(
        0.055,
        0.105,
        f"Near   {rows['near'][0]:.0f} px across {rows['near'][1]} joints       Far   {rows['far'][0]:.0f} px across {rows['far'][1]} joints",
        fontsize=10,
    )
    fig.text(
        0.055,
        0.042,
        "Vision measured the later poses in the original 1920 × 1080 frame.",
        fontsize=8.4,
    )
    save(
        fig,
        output,
        "The dashed figures give the model’s earlier forecast. Solid figures are later video detections. "
        "Both use the original picture coordinates. The pale lines show the calibrated singles court. "
        "The mean miss counts joints present in both estimates. The study uses one three-second interval.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["example", "court", "output"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    render(json.loads(args.example.read_text()), json.loads(args.court.read_text()), args.output)
