# Draw a shareable static figure from the numeric match snapshot, without reading video frames.
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from rogernet.match_view.pose import BONES

BLUE, ORANGE, INK = "#20578a", "#a34416", "#191919"


def _image_view(ax, record):
    dimensions = np.asarray(record["image_wh"])
    path, lead = np.asarray(record["trajectory_xy"]), np.asarray(record["lead_s"])
    turn = record["turn_index"]
    for person in record["players"].values():
        joints = {name: np.asarray(p[:2]) / dimensions for name, p in person["joints"].items()}
        for a, b in BONES:
            if a in joints and b in joints:
                ax.plot(*np.stack([joints[a], joints[b]]).T, color="#aaaaaa", lw=1.2)
    trail = np.asarray(record["trail_xy"])
    if len(trail):
        ax.plot(*trail.T, color="#6e610f", lw=3.0)
        ax.plot(*trail.T, color="#f9d52c", lw=1.9, label="Recent ball trail")
    ax.plot(*path[: turn + 1].T, c=BLUE, lw=1.8, label="Outgoing path")
    ax.plot(*path[turn:].T, c=ORANGE, lw=1.8, ls="--", label="Possible return")
    ax.plot(*path[0], "o", ms=5.8, mec=INK, mfc="white", label="Ball at cutoff", zorder=5)
    for seconds, marker in [(1, "s"), (2, "D")]:
        index = int(np.argmin(np.abs(lead - seconds)))
        ax.plot(*path[index], marker=marker, color=INK, ms=4.5, label=f"+{seconds} s")
    # Normalized image fractions still need the original pixel aspect ratio. Crop to the
    # area around play, keeping each axis in the original frame's coordinate system.
    ax.margins(x=0.22, y=0.08)
    ax.set_aspect(dimensions[1] / dimensions[0], adjustable="datalim")
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_xlabel("Horizontal fraction of frame")
    ax.set_ylabel("Vertical fraction of frame")
    ax.grid(color="#e4e4e4", lw=0.5)
    ax.set_axisbelow(True)


def _pose_view(ax, person, basis, limits):
    joints = (person or {}).get("joints3d", {})
    ax.set_aspect("equal")
    ax.set_xlim(*limits[0])
    ax.set_ylim(*limits[1])
    ax.set_axis_off()
    if "root" not in joints:
        ax.text(0.5, 0.5, "3D estimate unavailable", ha="center", transform=ax.transAxes)
        return
    root = np.asarray(joints["root"])
    points = {name: basis @ (np.asarray(p) - root) for name, p in joints.items()}
    for a, b in BONES:
        if a in points and b in points:
            ax.plot(*np.stack([points[a], points[b]]).T, c=INK, lw=2.1, solid_capstyle="round")
    ax.scatter(
        *np.stack(list(points.values())).T,
        s=11,
        facecolors="white",
        edgecolors=INK,
        linewidth=0.9,
        zorder=3,
    )


def save_figure(record: dict, stem: Path) -> list[Path]:
    """Write a PNG and vector PDF using only coordinates in a saved match-view JSON."""
    with mpl.rc_context(
        {
            "font.family": "DejaVu Serif",
            "font.size": 9.5,
            "axes.linewidth": 0.65,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "text.color": INK,
            "pdf.fonttype": 42,
        }
    ):
        fig = Figure(figsize=(9.6, 7.6), facecolor="white")
        fig.text(0.076, 0.946, "A two-second forecast of the ball’s path", fontsize=20)
        fig.text(
            0.076,
            0.906,
            f"RacketVision  /  {record['clip']}     ·     Frame {record['frame']}     ·     "
            f"Video time {record['cutoff_s']:.2f} s",
            fontsize=10,
        )
        fig.add_artist(
            Line2D([0.076, 0.955], [0.884, 0.884], transform=fig.transFigure, color=INK, lw=0.65)
        )
        fig.text(0.10, 0.84, "Ball trajectory in the camera view", fontsize=13, weight="bold")
        fig.text(0.56, 0.84, "Estimated 3D poses", fontsize=13, weight="bold")
        image_ax = fig.add_axes([0.105, 0.53, 0.373, 0.276])
        _image_view(image_ax, record)
        yaw, pitch = np.deg2rad([32.0, 12.0])
        basis = np.array(
            [
                [np.cos(yaw), 0, np.sin(yaw)],
                [-np.sin(yaw) * np.sin(pitch), np.cos(pitch), np.cos(yaw) * np.sin(pitch)],
            ]
        )
        joint_clouds = []
        for player in record["players"].values():
            joints = player.get("joints3d", {})
            if "root" in joints:
                joint_clouds.extend(
                    basis @ (np.asarray(v) - joints["root"]) for v in joints.values()
                )
        cloud = np.asarray(joint_clouds + [[-0.50, -0.80], [0.50, 0.80]])
        limits = np.stack([cloud.min(axis=0) - 0.12, cloud.max(axis=0) + 0.12], axis=1)
        for x, side in [(0.526, "near"), (0.743, "far")]:
            ax = fig.add_axes([x, 0.515, 0.207, 0.302])
            _pose_view(ax, record["players"].get(side), basis, limits)
            fig.text(x + 0.104, 0.495, f"{side.capitalize()} player", ha="center", fontsize=10)
        fig.text(0.56, 0.461, "Same scale and view, centred on each pelvis.", fontsize=9)
        handles, labels = image_ax.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper left",
            bbox_to_anchor=(0.090, 0.458),
            ncol=3,
            fontsize=8.4,
            frameon=False,
            handlelength=2.0,
            columnspacing=1.0,
        )
        fig.text(0.10, 0.354, "Where is the ball at each future time?", fontsize=13, weight="bold")
        time_ax = fig.add_axes([0.12, 0.176, 0.80, 0.143])
        lead = np.asarray(record["lead_s"])
        depth = np.asarray(record["trajectory_xy"])[:, 1]
        turn = record["turn_index"]
        time_ax.plot(lead[: turn + 1], depth[: turn + 1], c=BLUE, lw=1.9)
        time_ax.plot(lead[turn:], depth[turn:], c=ORANGE, lw=1.9, ls="--")
        for sec, marker in [(0, "o"), (1, "s"), (2, "D")]:
            i = int(np.argmin(abs(lead - sec)))
            time_ax.plot(
                lead[i], depth[i], marker=marker, ms=4.5, mfc=INK if sec else "white", mec=INK
            )
        time_ax.set_xlim(-0.025, 2.025)
        time_ax.invert_yaxis()
        time_ax.set_xticks([0, 0.5, 1, 1.5, 2])
        time_ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        time_ax.set_xlabel("Time ahead of the current frame (s)")
        time_ax.set_ylabel("Vertical fraction\nof frame")
        time_ax.grid(color="#e4e4e4", lw=0.5)
        time_ax.set_axisbelow(True)
        fig.add_artist(
            Line2D(
                [0.076, 0.955], [0.098, 0.098], transform=fig.transFigure, color="#aaaaaa", lw=0.6
            )
        )
        fig.text(
            0.076,
            0.064,
            f"One possible return follows a similar training rally ({record['training_clip']}). "
            "The yellow trail ends at the current ball.",
            fontsize=9,
        )
        fig.text(
            0.076,
            0.035,
            "Positions are in the camera image. A turn in the path does not identify the instant of racket contact.",
            fontsize=9,
        )
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        outputs = [stem.with_suffix(".png"), stem.with_suffix(".pdf")]
        for path in outputs:
            fig.savefig(path, dpi=200, facecolor="white")
        return outputs
