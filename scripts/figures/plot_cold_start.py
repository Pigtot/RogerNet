# Plot an observed video prefix, its single early forecast, and the later scoring mark without a broadcast frame.
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rogernet.experiments.cold_match_replay import collect
from rogernet.experiments.cold_start import SCALE


def example(directory, native_check):
    rows = collect(Path("outputs/Match Library"), Path("outputs/ball-heatmap/frozen-native-v1/raw"))
    rows = [r for r in rows if "x" in r]
    baseline = np.fromfile(directory / "raw-native.f32", dtype="f4").reshape(-1, 7, 2) * SCALE
    assert len(rows) == len(baseline)
    (ix,) = [
        i
        for i, r in enumerate(rows)
        if r["kind"] == "opening" and r["clip"] == "nrqXOFp1xJM-p2" and r["frame"] == 28
    ]
    row = rows[ix]
    issued = baseline[ix, 1]
    reference = row["target"]
    observed = row["x"][row["x"][:, 2] == 1]
    distance = float(np.linalg.norm(issued - reference))
    if abs(distance - native_check["miss_px"]) > 0.01:
        raise ValueError("Frozen scan and current app disagree for this illustration")
    return {
        "clip": row["clip"],
        "frame": row["frame"],
        "issue_s": row["at"],
        "target_frame_s": native_check["target_video_s"],
        "scoring_mark_s": row["target_t"],
        "past_t": (row["at"] + observed[:, 3].astype("f8")).tolist(),
        "past_xy_px": (observed[:, :2] * SCALE).tolist(),
        "forecast_xy_px": issued.tolist(),
        "scoring_xy_px": reference.tolist(),
        "miss_px": distance,
    }


def draw(ex, destination):
    previous = np.asarray(ex["past_xy_px"])
    pred, after = np.asarray(ex["forecast_xy_px"]), np.asarray(ex["scoring_xy_px"])
    fig, ax = plt.subplots(figsize=(5.2, 4.9))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.80, bottom=0.24)
    fig.text(0.08, 0.95, "Before a full second of play", fontsize=16, weight="bold")
    fig.text(0.08, 0.895, "Murray–Daniel, Doha   ·   Forecast issued at 0.93 s", fontsize=10.5)
    ax.plot(*previous.T, "o-", color=".38", markersize=3.5, lw=1.1, label="Earlier ball marks")
    ax.plot(*previous[-1], "o", color="black", ms=6, label="Latest ball mark")
    ax.plot(
        *pred,
        marker="s",
        ms=7,
        mfc="white",
        mec="black",
        mew=1.3,
        ls="none",
        label="Half-second forecast",
    )
    ax.plot(
        *after, marker="+", ms=11, color="black", mew=1.6, ls="none", label="Later reviewed mark"
    )
    ax.plot([pred[0], after[0]], [pred[1], after[1]], ls=":", color=".45", lw=1)
    ax.annotate(
        f"{ex['miss_px']:.0f} px",
        xy=(pred + after) / 2,
        xytext=(24, 18),
        textcoords="offset points",
        fontsize=10,
        arrowprops={"arrowstyle": "-", "color": ".3", "lw": 0.8},
    )
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()
    ax.margins(x=0.13, y=0.18)
    ax.set_xlabel("Horizontal image position (px)")
    ax.set_ylabel("Vertical image position (px)")
    ax.spines[["top", "right"]].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.51, 0.045),
        ncols=2,
        frameon=False,
        fontsize=9,
    )
    for suffix in (".png", ".pdf"):
        fig.savefig(destination.with_suffix(suffix), dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--native-check", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    ex = example(a.replay, json.loads(a.native_check.read_text()))
    a.out.with_suffix(".json").write_text(json.dumps(ex, indent=2) + "\n")
    draw(ex, a.out)
