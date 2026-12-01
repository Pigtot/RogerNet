# ------------------------------------------------------------
# contact_sheet.py — static frame grids so a human can review clips.
#
# A "contact sheet" (from film photography) is a page of small frames.
# Here: for each source, a few clips × a few moments, each labelled
# with clip id, frame index and true time. For RacketVision we also draw
# the HUMAN ball label (if that frame has one) so we can see whether the
# annotation sits on the ball.
#
# Output: outputs/acquisition/ (git-ignored — broadcast frames must not be shared).
# ------------------------------------------------------------

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rogernet.acquisition import inventory
from rogernet.config import inventory_dir, outputs_root, project_root, sources
from rogernet.plotting import style
from rogernet.video.frames import read_frames
from rogernet.video.probe import frame_times

RIGHTS = "Personal study only. Broadcast/footage rights NOT cleared: do not share these frames."
SOURCE_TERMS = {
    "racketvision-tennis": RIGHTS,
    "caltennis": "CalTennis, CC BY-NC 4.0 (non-commercial; attribution required). Personal study only.",
    "youtube": "ZooTennis.com and MPTennis via YouTube, CC BY (attribution required); event rights not "
               "independently verified. Personal study only.",
}


def _probes() -> dict:
    p = inventory_dir() / "probes.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _videos(source_id: str) -> list[str]:
    inv = inventory.load()
    return sorted(k for k, r in inv.items() if r["source_id"] == source_id and r["kind"] == "video")


def _manual_ball(video_rel: str) -> dict[int, tuple[float, float, int]]:
    """RacketVision: {frame: (x, y, visibility)} from tennis/all/<match>/csv/<rally>_ball.csv."""
    stem = Path(video_rel).stem
    match, rally = stem.rsplit("_", 1)
    p = project_root() / sources()["racketvision-tennis"]["local_dir"] / "tennis" / "all" / match / "csv" / f"{rally}_ball.csv"
    out = {}
    if p.exists():
        with open(p, newline="") as fh:
            rows = list(csv.DictReader(fh))
        for row in rows:
            out[int(row["Frame"])] = (float(row["X"]), float(row["Y"]), int(row["Visibility"]))
    return out


def sheet(source_id: str, n_clips: int = 4, n_frames: int = 5, title: str | None = None) -> list[Path]:
    probes = _probes()
    vids = [v for v in _videos(source_id) if probes.get(v, {}).get("opens")]
    if not vids:
        print(f"[{source_id}] no probed videos; run `python -m rogernet probe` first")
        return []
    pick = [vids[int(i)] for i in np.linspace(0, len(vids) - 1, min(n_clips, len(vids)))]
    style.apply()
    fig, axes = plt.subplots(len(pick), n_frames, figsize=(3.2 * n_frames, 2.1 * len(pick) + 1.4),
                             squeeze=False)
    fig_h = fig.get_size_inches()[1]
    fig.subplots_adjust(left=0.02, right=0.99, top=1 - 1.05 / fig_h, bottom=0.45 / fig_h, wspace=0.04,
                        hspace=0.32)
    for r, v in enumerate(pick):
        pr = probes[v]
        n = pr.get("decoded_frames") or pr["n_timestamps"]
        manual = _manual_ball(v) if source_id == "racketvision-tennis" else {}
        if manual:  # show frames that HAVE a human label, spread over the clip
            keys = sorted(manual)
            idx = [keys[int(i)] for i in np.linspace(0, len(keys) - 1, n_frames)]
        else:
            idx = [int(i) for i in np.linspace(0, n - 1, n_frames)]
        frames = read_frames(project_root() / v, idx, pr["width"], pr["height"], scale_width=480)
        sx = 480 / pr["width"]
        for c, i in enumerate(idx):
            ax = axes[r, c]
            ax.axis("off")
            if i not in frames:
                continue
            ax.imshow(frames[i])
            t = i / pr["fps_from_median_dt"] if pr.get("fps_from_median_dt") else float("nan")
            ax.set_title(f"{Path(v).stem[:22]}  f{i}  t≈{t:.2f}s", fontsize=7.5, weight="normal")
            if i in manual and manual[i][2] == 0:
                # Visibility 0 is stored as (0, 0): it means "no ball", never a position
                ax.text(0.02, 0.96, "label: ball not visible", transform=ax.transAxes, color="#ffd400",
                        fontsize=6.5, va="top", bbox={"facecolor": "black", "alpha": 0.5, "pad": 1})
            elif i in manual:
                x, y, vis = manual[i]
                ax.scatter([x * sx], [y * sx], s=90, facecolors="none", edgecolors="#ffd400",
                           linewidths=1.6, marker="o")
                ax.text(x * sx + 8, y * sx - 8, f"label v={vis}", color="#ffd400", fontsize=6.5)
    name = title or source_id
    style.frame(
        fig,
        f"Do the {name} clips look usable?",
        "Each row is one clip; columns are moments spread through it (frame index f, time t in s)."
        + (" Yellow circles = human ball labels." if source_id == "racketvision-tennis" else ""),
        "real",
        SOURCE_TERMS.get(source_id, RIGHTS),
    )
    out = outputs_root() / "acquisition" / f"contact_sheet_{source_id}"
    caption = (
        f"**Question:** are the {name} clips stable, wide, court-visible footage we can track a ball in?\n\n"
        "**How to read:** each row is one clip, columns are evenly spaced moments (for RacketVision: "
        "frames that have a human ball label, drawn as a yellow circle). Check the camera angle, whether "
        "the whole court is visible, and whether the label sits on the ball.\n\n"
        "**What it does not prove:** a few frames cannot reveal replays, slow motion or cuts between them; "
        "see the probe's scene-cut list. " + SOURCE_TERMS.get(source_id, RIGHTS)
    )
    return style.save(fig, out, caption)


def ball_track_figure(video_rel: str | None = None) -> list[Path]:
    """One RacketVision clip: human labels vs. detected/interpolated track, over a frame."""
    probes = _probes()
    vids = [v for v in _videos("racketvision-tennis") if probes.get(v, {}).get("opens")]
    if not vids:
        return []
    v = video_rel or vids[0]
    pr = probes[v]
    stem = Path(v).stem
    match, rally = stem.rsplit("_", 1)
    root = project_root() / sources()["racketvision-tennis"]["local_dir"] / "tennis"
    manual = _manual_ball(v)
    with open(root / "interp_ball" / match / rally / "results.csv", newline="") as fh:
        dense = list(csv.DictReader(fh))
    fps = pr["fps_from_median_dt"]
    pts = frame_times(project_root() / v)  # TRUE presentation times (s), sorted
    pts = pts - pts[0]

    def tsec(frame_idx: int) -> float:
        return float(pts[frame_idx]) if frame_idx < len(pts) else frame_idx / fps

    mid = sorted(manual)[len(manual) // 2]
    img = read_frames(project_root() / v, [mid], pr["width"], pr["height"])[mid]

    style.apply()
    fig = plt.figure(figsize=(13, 6.6))
    ax = fig.add_axes([0.02, 0.09, 0.60, 0.78])
    ax.imshow(img)
    ax.axis("off")
    dv = [r for r in dense if int(r["Visibility"]) == 1]
    ax.plot([float(r["X"]) for r in dv], [float(r["Y"]) for r in dv], "-", color="#3b4cc0", lw=1.2,
            alpha=0.85, label="dense track (model-detected + interpolated)")
    mk = [(f, *manual[f]) for f in sorted(manual) if manual[f][2] >= 1]
    sc = ax.scatter([m[1] for m in mk], [m[2] for m in mk], c=[tsec(m[0]) for m in mk], cmap="viridis",
                    s=26, edgecolors="white", linewidths=0.6, zorder=3, label="human labels (sparse)")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    cb = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("time of human label (s)")

    ax2 = fig.add_axes([0.70, 0.55, 0.28, 0.30])
    ax2.plot([tsec(int(r["Frame"])) for r in dense], [float(r["Confidence"]) for r in dense], color="#b40426")
    ax2.set_xlabel("time (s)")
    ax2.set_ylabel("detector confidence (0–1)")
    ax2.set_title("dense track confidence", fontsize=10)
    ax3 = fig.add_axes([0.70, 0.13, 0.28, 0.27])
    n = pr["decoded_frames"]
    ax3.eventplot([[tsec(f) for f in sorted(manual)]], colors="#1f2733", lineoffsets=1, linelengths=0.8)
    ax3.set_xlim(0, tsec(n - 1))
    ax3.set_yticks([])
    ax3.set_xlabel("time (s)")
    ax3.set_title(f"{len(manual)} human labels across {n} frames", fontsize=10)
    style.frame(
        fig,
        "Which ball positions are real labels and which are filled in?",
        f"Clip {stem} ({pr['width']}×{pr['height']}, {fps:.2f} fps). Dots = human labels coloured by time; "
        "blue line = dense track that a model detected and interpolated.",
        "real",
        "Provenance matters: only the dots are human annotations. " + RIGHTS,
    )
    caption = (
        "**Question:** how much of the RacketVision ball track was actually labelled by a person?\n\n"
        f"**How to read:** the frame is from clip {stem}. Coloured dots are human ball labels (colour = "
        "time); the blue line is the dense track from the dataset's interp_ball file, which carries a "
        "detector confidence (right, top). The tick strip (right, bottom) shows when human labels exist.\n\n"
        "**What it does / does not prove:** it shows the labels are sparse, so dense-track scores must be "
        "reported separately from human-label scores. It does not measure detector accuracy. " + RIGHTS
    )
    return style.save(fig, outputs_root() / "acquisition" / f"ball_provenance_{stem}", caption)


def caltennis_views() -> list[Path]:
    """One synchronized moment seen from every CalTennis camera view in the session."""
    probes = _probes()
    vids = [v for v in _videos("caltennis") if probes.get(v, {}).get("opens")]
    if not vids:
        return []
    style.apply()
    fig, axes = plt.subplots(1, len(vids), figsize=(6.2 * len(vids), 5.4), squeeze=False)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.76, bottom=0.08, wspace=0.05)
    for ax, v in zip(axes[0], vids):
        pr = probes[v]
        ts_path = project_root() / v.replace(".mp4", "_timestamps.npy")
        ts = np.load(ts_path) if ts_path.exists() else None
        i = (pr["decoded_frames"] or pr["n_timestamps"]) // 2
        img = read_frames(project_root() / v, [i], pr["width"], pr["height"], scale_width=960)[i]
        ax.imshow(img)
        ax.axis("off")
        tlabel = f"timestamp[{i}]={float(ts[i]):.3f}" if ts is not None and i < len(ts) else "no timestamp"
        ax.set_title(f"{Path(v).stem[-30:]}\nframe {i}, {tlabel}", fontsize=8.5, weight="normal")
    style.frame(
        fig,
        "What does one CalTennis session look like from each camera?",
        "Middle frame of each camera view in the downloaded session (frame index + its recorded timestamp).",
        "real",
        "CalTennis, CC BY-NC 4.0. Views share a session; their clocks are compared in the acquisition report.",
    )
    caption = (
        "**Question:** do the CalTennis views of one session show the same court from different angles?\n\n"
        "**How to read:** one panel per camera; titles show the frame index and the value stored in that "
        "view's *_timestamps.npy file.\n\n"
        "**What it does not prove:** the middle frames are not necessarily the same instant across views; "
        "synchronization must be checked from the timestamp files, not from this picture."
    )
    return style.save(fig, outputs_root() / "acquisition" / "caltennis_session_views", caption)


def make_all(source: str | None = None) -> None:
    jobs = {
        "racketvision-tennis": lambda: sheet("racketvision-tennis", title="RacketVision (pro broadcast)")
        + ball_track_figure(),
        "caltennis": lambda: sheet("caltennis", n_clips=4, title="CalTennis (college/recreational)")
        + caltennis_views(),
        "youtube": lambda: sheet("youtube", n_clips=7, title="YouTube CC (ZooTennis, MPTennis)"),
    }
    for sid, job in jobs.items():
        if source in (None, sid):
            for p in job():
                print(p.relative_to(project_root()))
