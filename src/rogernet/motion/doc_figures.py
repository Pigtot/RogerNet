# Export the player-transformer results as black-and-white, single-column documentation figures.
#
#   body-error-by-horizon   held-out body-shape error vs time ahead, every method (line pattern + marker)
#   heldout-forehand        one held-out forehand at +0.2 / +0.5 / +1.0 s: measured vs forecast skeleton
#   player-motion.json      the numbers behind both figures (copied from the run, nothing recomputed)
# Usage:  python -m rogernet.motion.doc_figures runs/motion_mocap/latest docs/figures/player-motion

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rogernet.plotting.publication import PRINT_STYLE, heading, save_pair
from rogernet.skeleton.body import BONES

STYLE = {  # method: (grey level, line pattern, marker, marker fill)
    "player transformer": ("0.0", "-", "o", "black"),
    "joint-token transformer": ("0.2", (0, (5, 1.5)), "v", "0.2"),
    "GRU": ("0.0", "--", "s", "white"),
    "motion matching (5 nearest)": ("0.35", "-.", "D", "white"),
    "constant velocity": ("0.45", ":", "^", "0.45"),
    "zero velocity": ("0.55", (0, (1, 1)), "x", "0.55"),
}


def _rows(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def draw_horizon(run: Path, folder: Path) -> None:
    rows = _rows(run / "data" / "error_by_horizon.csv")
    with plt.rc_context(PRINT_STYLE):
        fig, ax = plt.subplots(figsize=(3.5, 3.6))
        fig.subplots_adjust(left=0.17, right=0.97, top=0.80, bottom=0.30)
        heading(
            fig,
            "How far off is the predicted body?",
            "Players never seen in training (16, one fold each)",
        )
        for m, (grey, ls, mk, fill) in STYLE.items():
            r = [x for x in rows if x["method"] == m]
            ax.plot(
                [float(x["t_s"]) for x in r],
                [float(x["body_shape_mm"]) for x in r],
                color=grey,
                ls=ls,
                lw=1.1,
                marker=mk,
                mfc=fill,
                markevery=10,
                ms=3.6,
                label=m.replace(" (5 nearest)", ""),
            )
        ax.set_xlabel("Time after the cutoff (s)")
        ax.set_ylabel("Mean joint error (mm)")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", linewidth=0.4, color="0.85")
        fig.legend(
            loc="lower center",
            ncols=2,
            fontsize=8,
            handlelength=2.4,
            columnspacing=1.0,
            bbox_to_anchor=(0.55, 0.0),
        )
        save_pair(fig, folder, "body-error-by-horizon")


def _skel(ax, pose, color, ls, lw):
    for p, c in BONES:
        ax.plot(
            [pose[p, 1], pose[c, 1]],
            [pose[p, 2], pose[c, 2]],
            color=color,
            ls=ls,
            lw=lw,
            solid_capstyle="round",
        )


def draw_example(run: Path, folder: Path) -> dict | None:
    ex = json.loads((run / "data" / "examples.json").read_text())
    if not ex:
        return None
    z = np.load(run / "data" / "examples.npz")
    sel = json.loads((run / "metrics.json").read_text())["selected_by_validation"]
    prefix, future, pred = z["0__prefix"], z["0__future"], z[f"0__{sel}"]
    times = (0.2, 0.5, 1.0)
    errs = []
    with plt.rc_context(PRINT_STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(3.5, 2.55), sharey=True)
        fig.subplots_adjust(left=0.13, right=0.99, top=0.72, bottom=0.215, wspace=0.06)
        heading(
            fig,
            f"A held-out {ex[0]['stroke']}",
            "Front view; black = forecast, grey dotted = measured",
        )
        lo = min(prefix[..., 1].min(), future[..., 1].min(), pred[..., 1].min()) - 0.1
        hi = max(prefix[..., 1].max(), future[..., 1].max(), pred[..., 1].max()) + 0.1
        for ax, tt in zip(axes, times, strict=True):
            h = round(tt * 50) - 1
            _skel(ax, prefix[-1], "0.82", "-", 0.8)
            _skel(ax, future[h], "0.45", ":", 1.4)
            _skel(ax, pred[h], "black", "-", 1.1)
            e = float(
                np.linalg.norm(
                    (pred[h] - pred[h][:1]) - (future[h] - future[h][:1]), axis=-1
                ).mean()
                * 1000
            )
            errs.append(e)
            ax.set_title(f"+{tt:.1f} s · {e:.0f} mm", fontsize=8.5)
            ax.set_xlim(lo, hi)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
        axes[0].set_ylabel("Height (m)")
        fig.text(0.56, 0.085, "Across the body (m)", ha="center", size=9)
        fig.text(
            0.56,
            0.012,
            "Light grey = observed pose at the cutoff",
            ha="center",
            size=7.5,
            color="0.3",
        )
        save_pair(fig, folder, "heldout-forehand")
    return {
        **ex[0],
        "model": sel,
        "body_shape_error_mm_at": dict(zip([f"+{t}s" for t in times], errs, strict=True)),
    }


def publish(run: Path, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    draw_horizon(run, folder)
    example = draw_example(run, folder)
    res = json.loads((run / "metrics.json").read_text())
    keep = {
        m: {
            k: res["metrics"][m][k]
            for k in (
                "body shape (root-relative)",
                "on the floor (global)",
                "root path (pelvis)",
                "bone_length_error_mm",
            )
        }
        for m in res["metrics"]
    }
    summary = {
        "source_run": run.resolve().name,
        "selected_by_validation": res["selected_by_validation"],
        # player names stay out of the docs; figures number the people instead
        "audit": {k: v for k, v in res["audit"].items() if k != "players"},
        "windows_skipped_glitch_rule": res["windows_skipped_glitch_rule"],
        "n_test_windows_pooled": res["n_test_windows_pooled"],
        "error_mm_mean_lo_hi": keep,
        "example": {k: v for k, v in (example or {}).items() if k not in ("player", "file")},
    }
    (folder / "player-motion.json").write_text(json.dumps(summary, indent=1, default=float))
    with open(folder / "error_by_horizon.csv", "w") as fh:
        fh.write((run / "data" / "error_by_horizon.csv").read_text())
    return folder


if __name__ == "__main__":
    print(publish(Path(sys.argv[1]), Path(sys.argv[2])))
