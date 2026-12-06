# Compare two real issued ball flights with a visually located contact on the same native court.
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rogernet.plotting.style import apply, save


def render(flights, review, destination):
    apply()
    if flights["movie"] != review["movie"]:
        raise ValueError("Court and contact belong to different movies.")
    ref = review["reference"]
    contact = np.array(ref["estimated_xy_pixels"])
    fig, axes = plt.subplots(2, 1, figsize=(5.25, 6.0))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.845, bottom=0.17, hspace=0.40)
    fig.text(0.055, 0.97, "Forecasting a bounce on court", fontsize=16, weight="bold", va="top")
    fig.text(0.055, 0.915, "Murray–Daniel, Doha  ·  Same shot, two issue times", fontsize=10)
    for ax, issued in zip(axes, flights["flights"], strict=True):
        for line in flights["courtLines"]:
            ax.plot(*np.array(line).T, color="0.70", lw=0.9, zorder=0)
        track = np.array(issued["curve"])
        # New exports distinguish the ball center one radius up from the touch point on the floor.
        endpoint = np.asarray(issued.get("landingXY", track[-1]))
        error = np.linalg.norm(endpoint - contact)
        ax.plot(*track.T, color="black", lw=1.75, ls=(0, (4, 2)))
        ax.plot(*track[0], marker="o", ms=4.2, mfc="black", mec="black")
        ax.plot(*endpoint, marker="o", ms=8.5, mfc="white", mec="black", mew=1.3)
        ax.plot(*contact, marker="+", ms=10, mew=1.7, color="black")
        ax.set(aspect="equal", xlim=(200, 1790), ylim=(985, 55))
        ax.axis("off")
        ax.set_title(
            f"{issued['cutoff']:.2f} s forecast   ·   {error:.0f} px miss",
            loc="left",
            fontsize=11,
            weight="bold",
            pad=3,
        )
    fig.text(
        0.055,
        0.116,
        "●  Start of forecast       ○  Forecast bounce       +  Reviewed contact",
        fontsize=9.2,
    )
    fig.text(
        0.055,
        0.045,
        "The ball changed direction near 8.73 s. Codex marked the contact\nto about 15 pixels in the 1920 × 1080 recording.",
        fontsize=8.7,
        linespacing=1.32,
    )
    save(
        fig,
        destination,
        "The dashed paths are native first-flight forecasts. The contact reference was estimated visually by Codex from the original movie. This deliberately selected example illustrates one approach.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("flights", type=Path)
    p.add_argument("review", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    render(
        json.loads(args.flights.read_text()), json.loads(args.review.read_text()), args.destination
    )
