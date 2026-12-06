# Draw saved camera and foot forecasts from two real matches without including broadcast images.

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from score_pan_tracking import COURT, DOC, WH, WORK, project, read


def main():
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 1, figsize=(5.3, 6.6), gridspec_kw={"height_ratios": [1.18, 1]})
        fig.subplots_adjust(left=0.15, right=0.96, top=0.94, bottom=0.09, hspace=0.77)
        ax = axes[0]
        layout = read(COURT / "court-vina.json")["movies"]["vina"]
        points = np.array([[p["x"], p["y"]] for p in layout["corners"]]) * WH
        target = next(
            r for r in read(DOC / "moving-court-marks.json")["frames"] if r["frame"] == 80
        )
        transform = next(r["h"] for r in read(WORK / "features.json") if r["frame"] == 80)
        for group, ls, color, label in [
            (points, "--", "0.55", "Original camera"),
            ([project(transform, p) for p in points], "-", "0.12", "Updated camera"),
        ]:
            pts = np.asarray(group)[[0, 1, 3, 2, 0]]
            ax.plot(*pts.T, ls, color=color, lw=1.65, label=label)
        marks = np.asarray([target[k] for k in ["near_left", "near_center", "near_right"]])
        ax.scatter(
            *marks.T,
            marker="x",
            s=49,
            color="black",
            linewidths=1.5,
            zorder=5,
            label="Marked service line",
        )
        ax.set(
            xlim=(0, 1610),
            ylim=(1070, 555),
            xlabel="Horizontal position in the movie (pixels)",
            ylabel="Vertical position (pixels)",
        )
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(
            "A   Service boxes after a camera pan", loc="left", weight="bold", fontsize=11, pad=9
        )
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.42),
            ncol=3,
            frameon=False,
            fontsize=7.7,
            handlelength=2.0,
            columnspacing=1.2,
        )
        ax = axes[1]
        name = "KX7RO1Mz33c"
        for file, label, ls, marker, color in [
            ("paused-players", "Previous foot target", "--", "s", "0.45"),
            ("stable-players", "Revised foot target", "-", "o", "0.10"),
        ]:
            r = [r for r in read(WORK / (file + ".json"))[name] if 8.23 <= r["t"] <= 8.85]
            ax.plot(
                [v["t"] for v in r],
                [v["nearTarget"][0] for v in r],
                ls,
                color=color,
                lw=1.5,
                marker=marker,
                ms=4,
                mfc="white",
                label=label,
            )
        ax.plot(
            [v["t"] for v in r],
            [v["nearFoot"][0] for v in r],
            ":",
            color=".3",
            marker="+",
            ms=6,
            label="Tracked foot at cutoff",
        )
        ax.set(
            xlabel="Forecast issue time in the movie (seconds)",
            ylabel="Horizontal position (pixels)",
            ylim=(100, 1200),
            xticks=[8.25, 8.42, 8.58, 8.75],
        )
        ax.set_title(
            "B   Near player’s three-second foot target",
            loc="left",
            weight="bold",
            fontsize=11,
            pad=9,
        )
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.29),
            frameon=False,
            ncol=3,
            fontsize=7.7,
            handlelength=1.75,
            columnspacing=0.8,
        )
        fig.savefig(DOC / "moving-court.png", dpi=180, bbox_inches="tight", pad_inches=0.16)
        fig.savefig(DOC / "moving-court.pdf", bbox_inches="tight", pad_inches=0.16)
        plt.close(fig)


if __name__ == "__main__":
    main()
