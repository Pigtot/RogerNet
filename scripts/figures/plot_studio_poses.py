# Render a numeric, footage-free comparison of two held player forecasts and the actual target poses.
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt

from rogernet.plotting.style import apply, save

LIMBS = [("nose", "neck"), ("neck", "root")]
for side in ("left", "right"):
    for chain in [
        ["neck", side + "Shoulder", side + "Elbow", side + "Wrist"],
        ["root", side + "Hip", side + "Knee", side + "Ankle"],
    ]:
        LIMBS.extend(itertools.pairwise(chain))


def render(record, destination):
    apply()
    frames = [record[k] for k in ("observed", "forecast", "later")]
    size = np.array([record["width"], record["height"]])
    fig = plt.figure(figsize=(5.7, 6.5), facecolor="white")
    grid = fig.add_gridspec(
        2, 3, left=0.05, right=0.95, bottom=0.17, top=0.72, hspace=0.65, wspace=0.11
    )
    fig.text(0.05, 0.96, "Player poses three seconds ahead", fontsize=16, weight="bold", va="top")
    fig.text(0.05, 0.895, "Murray vs. Daniel in Doha  ·  Local model using video only", fontsize=10)
    errors = []
    for r, athlete in enumerate(("near", "far")):
        absolute, centered = [], []
        for frame in frames:
            points = {name: np.array(xy) * size for name, xy in frame[athlete].items()}
            absolute.append(points)
            if points:
                origin = points.get("root")
                if origin is None:
                    origin = np.mean(list(points.values()), axis=0)
                centered.append({k: v - origin for k, v in points.items()})
            else:
                centered.append({})
        coords = [p for pose in centered for p in pose.values()]
        box = np.array(coords) if coords else np.array([[-1, -1], [1, 1]])
        lo, hi = box.min(axis=0), box.max(axis=0)
        margin = max(2, 0.08 * max(hi - lo))
        middle = (lo + hi) / 2
        span = max(hi - lo) / 2 + margin
        for c, pose in enumerate(centered):
            ax = fig.add_subplot(grid[r, c])
            ax.set_aspect("equal")
            ax.set_xlim(middle[0] - span, middle[0] + span)
            ax.set_ylim(middle[1] + span, middle[1] - span)
            ax.axis("off")
            if r == 0:
                title = ("Video input", "Forecast", "Later video")[c]
                ax.set_title(f"{title}\n{frames[c]['seconds']:.2f} s", fontsize=10, pad=6)
            for a, b in LIMBS:
                if a in pose and b in pose:
                    x, y = np.transpose([pose[a], pose[b]])
                    ax.plot(
                        x,
                        y,
                        color="black",
                        lw=1.5,
                        ls="--" if c == 1 else "-",
                        solid_capstyle="round",
                    )
            if pose:
                ax.scatter(
                    *np.array(list(pose.values())).T,
                    s=9,
                    edgecolor="black",
                    facecolor="white" if c == 1 else "black",
                    linewidth=0.6,
                    zorder=3,
                )
            else:
                ax.text(
                    0.5, 0.5, "No joints detected", ha="center", transform=ax.transAxes, fontsize=8
                )
        shared = absolute[1].keys() & absolute[2].keys()
        label = athlete.capitalize() + " player"
        if shared:
            miss = np.mean(
                [np.linalg.norm(absolute[1][k] - absolute[2][k]) for k in sorted(shared)]
            )
            label += f"  ·  {miss:.0f} px mean miss across {len(shared)} joints"
            errors.append(f"{miss:.1f} pixels across {len(shared)} {athlete}-player joints")
        fig.text(0.05, (0.835, 0.425)[r], label, fontsize=10, weight="bold")
    fig.text(
        0.05,
        0.067,
        "Apple Vision measured the solid figures in the two video frames.\n"
        "Each row centers the figures at the same scale to show changes in posture.\n"
        f"Errors include movement across the original {int(size[0])} × {int(size[1])} picture.",
        fontsize=9,
        linespacing=1.45,
    )
    save(
        fig,
        destination,
        f"At {frames[0]['seconds']:.2f} seconds in the local Murray–Daniel demo, RogerNet predicted "
        f"both players’ poses at {frames[1]['seconds']:.2f} seconds using the video alone. The dashed "
        "figures preserve that forecast. Apple Vision measured the solid figures in the input and "
        "later video frames. The figures are centered to compare posture. In the original image "
        "coordinates the mean distance to the later Vision measurements was "
        + " and ".join(errors)
        + ". Each mean uses only joints available in both the forecast and the later measurement. "
        "This example comes from one point.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    render(json.loads(args.example.read_text()), args.destination)
