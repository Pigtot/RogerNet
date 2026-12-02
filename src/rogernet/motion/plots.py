# ------------------------------------------------------------
# plots.py — static figures for the player transformer, drawn ONLY from the run folder
# (data/*.csv|json|npz, logs/*.csv, metrics.json), plus a readable PDF with explanations.
#
#   mo_fig1_data         what is in Tennis-MoCap: takes per player × stroke (counts)
#   mo_fig2_training     training / validation mistake score per fold
#   mo_fig3_horizon      joint error vs forecast horizon: body shape, global, root path
#   mo_fig4_joints       which joints are hardest at 0.5 s
#   mo_fig5_strokes      error by stroke type and by held-out player at 0.5 s
#   mo_fig6_storyboard   one held-out forehand: measured vs predicted skeletons, front + side view
# Skeleton drawings: measured future = grey dotted bones, forecast = coloured solid bones,
# the observed pose at t0 = black. These are MEASURED (mocap) vs PREDICTED joints — real poses,
# not illustrative articulation.
# ------------------------------------------------------------

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from rogernet.motion.mocap import STROKES
from rogernet.plotting import style
from rogernet.rally import report
from rogernet.rally.render import save_fig
from rogernet.skeleton.body import BONES, JOINTS

M = {
    "player transformer": ("#0B3C8C", "-", "o"),
    "joint-token transformer": ("#4C9BE8", "-", "v"),
    "GRU": ("#8B5A9F", "-", "s"),
    "motion matching (5 nearest)": ("#2E8B57", "--", "D"),
    "constant velocity": ("#D55E00", ":", "^"),
    "zero velocity": ("#7f7f7f", "-.", "x"),
}
LABEL = "REAL MOTION CAPTURE (lab, Tennis-MoCap)"


def _rows(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def fig_data(run: Path):
    a = json.loads((run / "data" / "audit.json").read_text())
    players = a["players"]
    strokes = list(STROKES.values())
    cnt = np.zeros((len(players), len(strokes)), int)
    sec = np.zeros_like(cnt, dtype=float)
    for t in a["per_take"]:
        i, j = players.index(t["player"]), strokes.index(t["stroke"])
        cnt[i, j] += 1
        sec[i, j] += t["seconds"]
    fig, ax = plt.subplots(figsize=(10.5, 7.6))
    fig.subplots_adjust(left=0.16, right=0.93, top=0.84, bottom=0.12)
    im = ax.imshow(sec, cmap="Blues", aspect="auto")
    for i in range(len(players)):
        for j in range(len(strokes)):
            ax.text(
                j,
                i,
                f"{sec[i, j]:.0f} s" if cnt[i, j] else "—",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if sec[i, j] > sec.max() * 0.6 else "#1f2733",
            )
    ax.set_xticks(range(len(strokes)), strokes, rotation=20)
    ax.set_yticks(
        range(len(players)), [f"player {i + 1:02d}" for i in range(len(players))], fontsize=8
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.set_label("seconds of measured motion (sequential scale)")
    style.frame(
        fig,
        "What motion did we learn from?",
        f"{a['files_used']} motion-capture takes, {a['n_players']} league players, {a['minutes']:.0f} minutes at "
        f"{a['fps'][0]:.0f} Hz. Each cell = seconds of one player repeating one stroke. Player names are replaced "
        "by numbers.",
        LABEL,
        f"skipped: {', '.join(a['files_skipped_no_label']) or 'none'} (no label)",
    )
    return fig


def fig_training(run: Path):
    res = json.loads((run / "metrics.json").read_text())
    names = list(res["mean_best_val_loss_dm2"])
    fig, axes = plt.subplots(
        1, len(names), figsize=(5.0 * len(names), 5.2), sharey=True, squeeze=False
    )
    axes = axes[0]
    fig.subplots_adjust(left=0.06, right=0.99, top=0.78, bottom=0.2, wspace=0.08)
    for ax, name in zip(axes, names, strict=True):
        for p in sorted((run / "logs").glob(f"{name.replace(' ', '_')}_fold*_epochs.csv")):
            r = _rows(p)
            fold = int(p.stem.split("_fold")[1].split("_")[0])
            c = plt.cm.viridis(fold / 4)
            e = [int(x["epoch"]) for x in r]
            ax.plot(e, [float(x["train_loss"]) for x in r], color=c, ls="--", lw=1)
            v = [float(x["val_loss"]) for x in r]
            ax.plot(e, v, color=c, lw=1.8, label=f"fold {fold} validation")
            ax.scatter(
                int(np.argmin(v)), min(v), s=90, facecolor="none", edgecolor=c, lw=1.6, zorder=5
            )
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        star = "  ← chosen on validation" if name == res["selected_by_validation"] else ""
        ax.set_title(
            f"{name}{star}\nmean best validation {res['mean_best_val_loss_dm2'][name]:.3f} dm²",
            fontsize=9.5,
        )
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("mistake score: mean squared joint error (dm², log scale)")
    style.frame(
        fig,
        "Did the player networks learn, and when did we stop?",
        "Dashed = training, solid = validation (new people the network never trains on); circle = kept "
        "checkpoint. Lower = better. Test players are not used here.",
        LABEL,
        "numbers: logs/*_epochs.csv",
    )
    return fig


def fig_horizon(run: Path):
    rows = _rows(run / "data" / "error_by_horizon.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.78, bottom=0.25, wspace=0.22)
    for ax, (col, title) in zip(
        axes,
        (
            ("body_shape_mm", "body shape (each pose minus its pelvis)"),
            ("global_mm", "whole body on the floor"),
            ("root_mm", "root path (pelvis only)"),
        ),
        strict=True,
    ):
        for m, (c, ls, mk) in M.items():
            r = [x for x in rows if x["method"] == m]
            ax.plot(
                [float(x["t_s"]) for x in r],
                [float(x[col]) for x in r],
                color=c,
                ls=ls,
                marker=mk,
                markevery=10,
                ms=5,
                label=m,
            )
        for h in (0.2, 0.5, 1.0):
            ax.axvline(h, color="#bbbbbb", lw=0.8, ls="--")
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("time after the cutoff (s)")
        ax.set_ylabel("mean joint error (mm)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(
        h, lab, loc="lower center", ncol=5, fontsize=8.8, frameon=False, bbox_to_anchor=(0.5, 0.04)
    )
    style.frame(
        fig,
        "How far off is the predicted body, the further ahead we look?",
        "Average distance between predicted and measured joints for players the model never saw (4 folds, each "
        "of the 16 players tested once). Lower = better. Left = the swing itself; right = where the body goes.",
        LABEL,
        "numbers: data/error_by_horizon.csv",
    )
    return fig


def fig_joints(run: Path, hs: str = "@0.5"):
    met = json.loads((run / "metrics.json").read_text())["metrics"]
    sel = json.loads((run / "metrics.json").read_text())["selected_by_validation"]
    order = np.argsort([met[sel]["per_joint_mm"][hs][j] for j in JOINTS])
    fig, ax = plt.subplots(figsize=(10, 7.4))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.84, bottom=0.12)
    y = np.arange(len(JOINTS))
    meths = [
        m
        for m in (
            "zero velocity",
            "motion matching (5 nearest)",
            "GRU",
            "player transformer",
            "joint-token transformer",
        )
        if m in met
    ]
    bw = 0.8 / len(meths)
    for i, m in enumerate(meths):
        c, _, _mk = M[m]
        ax.barh(
            y + (i - (len(meths) - 1) / 2) * bw,
            [met[m]["per_joint_mm"][hs][JOINTS[k]] for k in order],
            bw,
            color=c,
            hatch=["", "..", "//", "", "\\\\"][i],
            edgecolor="white",
            label=m,
        )
    ax.set_yticks(y, [JOINTS[k].replace("_", " ") for k in order])
    ax.set_xlabel(f"body-shape error at {hs[1:]} s ahead (mm, each joint relative to the pelvis)")
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(alpha=0.25, axis="x")
    style.frame(
        fig,
        "Which body parts are hardest to predict?",
        f"Root-relative error {hs[1:]} s after the cutoff, per joint, pooled over all held-out players. The pelvis "
        "is 0 by definition (everything is measured relative to it).",
        LABEL,
        "numbers: metrics.json (per_joint_mm)",
    )
    return fig


def fig_strokes(run: Path, hs: str = "@0.5"):
    met = json.loads((run / "metrics.json").read_text())["metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1, 1.3]})
    fig.subplots_adjust(left=0.06, right=0.985, top=0.78, bottom=0.24, wspace=0.18)
    strokes = list(met["zero velocity"]["per_stroke_mm"])  # every run has the baselines
    x = np.arange(len(strokes))
    meths = [
        m
        for m in (
            "zero velocity",
            "motion matching (5 nearest)",
            "GRU",
            "player transformer",
            "joint-token transformer",
        )
        if m in met
    ]
    bw = 0.8 / len(meths)
    for i, m in enumerate(meths):
        c = M[m][0]
        axes[0].bar(
            x + (i - (len(meths) - 1) / 2) * bw,
            [met[m]["per_stroke_mm"][s][hs] for s in strokes],
            bw,
            color=c,
            hatch=["", "..", "//", "", "\\\\"][i],
            edgecolor="white",
            label=m,
        )
    axes[0].set_xticks(x, strokes, rotation=20)
    axes[0].set_ylabel(f"body-shape error at {hs[1:]} s (mm)")
    axes[0].grid(alpha=0.25, axis="y")
    axes[0].set_title("by stroke type", fontsize=10)
    players = sorted(met["zero velocity"]["per_player_mm"])
    for i, m in enumerate(meths):
        c, _, mk = M[m]
        axes[1].scatter(
            np.arange(len(players)) + (i - (len(meths) - 1) / 2) * 0.12,
            [met[m]["per_player_mm"][p][hs] for p in players],
            color=c,
            marker=mk,
            s=28,
            label=m,
        )
    everyone = json.loads((run / "data" / "audit.json").read_text())[
        "players"
    ]  # same numbers as fig 1
    axes[1].set_xticks(
        np.arange(len(players)), [f"{everyone.index(p) + 1:02d}" for p in players], fontsize=8
    )
    axes[1].set_xlabel("held-out player (numbered as in the data figure)")
    axes[1].grid(alpha=0.25, axis="y")
    axes[1].set_title("by player: every point is a person the model never trained on", fontsize=10)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(
        h, lab, loc="lower center", ncol=5, fontsize=8.8, frameon=False, bbox_to_anchor=(0.5, 0.03)
    )
    style.frame(
        fig,
        "Does it work for every stroke and every new player?",
        f"Body-shape error {hs[1:]} s ahead. Left: grouped by stroke. Right: one point per held-out player and "
        "method — the spread shows how much new people differ.",
        LABEL,
        "numbers: metrics.json",
    )
    return fig


def _draw_skel(ax, pose, a, b, color, ls="-", lw=1.6, alpha=1.0):
    for p, c in BONES:
        ax.plot(
            [pose[p, a], pose[c, a]],
            [pose[p, b], pose[c, b]],
            color=color,
            ls=ls,
            lw=lw,
            alpha=alpha,
            solid_capstyle="round",
        )


def fig_storyboard(run: Path):
    ex = json.loads((run / "data" / "examples.json").read_text())
    if not ex:
        return None
    z = np.load(run / "data" / "examples.npz")
    e = ex[0]
    sel = json.loads((run / "metrics.json").read_text())["selected_by_validation"]
    get = lambda k: z[f"0__{k}"]
    prefix, future = get("prefix"), get("future")
    times = (0.2, 0.5, 1.0)
    fig, axes = plt.subplots(2, 4, figsize=(14, 8.6))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.83, bottom=0.12, hspace=0.25, wspace=0.08)
    views = ((1, 2, "front view (y across, z up)"), (0, 2, "side view (x forward, z up)"))
    allp = np.concatenate([prefix, future, get(sel)])
    for r, (a, b, vname) in enumerate(views):
        lim_a = (allp[..., a].min() - 0.15, allp[..., a].max() + 0.15)
        for col in range(4):
            ax = axes[r, col]
            if col == 0:
                for k in range(0, len(prefix), 10):
                    _draw_skel(
                        ax, prefix[k], a, b, "#000000", lw=1.0, alpha=0.15 + 0.7 * k / len(prefix)
                    )
                _draw_skel(ax, prefix[-1], a, b, "#000000", lw=2.0)
                ax.plot(
                    prefix[:, JOINTS.index("r_wrist"), a],
                    prefix[:, JOINTS.index("r_wrist"), b],
                    color="#000000",
                    lw=0.8,
                    ls="-",
                )
                ax.set_title(
                    "observed: last 1.0 s up to t0\n(fainter = earlier)" if r == 0 else "",
                    fontsize=9.5,
                )
            else:
                h = round(times[col - 1] * 50) - 1
                _draw_skel(ax, prefix[-1], a, b, "#000000", lw=0.8, alpha=0.25)
                _draw_skel(
                    ax,
                    get("zero velocity")[h],
                    a,
                    b,
                    M["zero velocity"][0],
                    ls="-.",
                    lw=1.0,
                    alpha=0.8,
                )
                _draw_skel(ax, future[h], a, b, "#7a7a7a", ls=":", lw=2.2)
                _draw_skel(ax, get(sel)[h], a, b, M[sel][0], lw=1.8)
                wr = JOINTS.index("r_wrist")
                ax.plot(
                    future[: h + 1, wr, a], future[: h + 1, wr, b], color="#7a7a7a", ls=":", lw=1
                )
                ax.plot(get(sel)[: h + 1, wr, a], get(sel)[: h + 1, wr, b], color=M[sel][0], lw=1)
                err = (
                    np.linalg.norm(
                        (get(sel)[h] - get(sel)[h][:1]) - (future[h] - future[h][:1]), axis=-1
                    ).mean()
                    * 1000
                )
                if r == 0:
                    ax.set_title(
                        f"t0 + {times[col - 1]:.1f} s\nbody-shape error {err:.0f} mm", fontsize=9.5
                    )
            ax.set_xlim(*lim_a)
            ax.set_ylim(-0.05, allp[..., 2].max() + 0.15)
            ax.set_aspect("equal")
            ax.grid(alpha=0.2)
            ax.tick_params(labelsize=7)
            if col == 0:
                ax.set_ylabel(f"{vname}\nheight z (m)", fontsize=8.5)
    fig.legend(
        handles=[
            Line2D(
                [], [], color="#000000", lw=2, label="observed pose at t0 (black; faint = earlier)"
            ),
            Line2D(
                [],
                [],
                color="#7a7a7a",
                ls=":",
                lw=2.2,
                label="MEASURED future (revealed after forecasting)",
            ),
            Line2D([], [], color=M[sel][0], lw=1.8, label=f"{sel} forecast (chosen on validation)"),
            Line2D([], [], color=M["zero velocity"][0], ls="-.", label="zero-velocity baseline"),
            Line2D([], [], color="#444444", lw=0.8, label="thin line = right-wrist path"),
        ],
        loc="lower center",
        ncol=3,
        fontsize=8.5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.015),
    )
    style.frame(
        fig,
        f"A held-out {e['stroke']}: predicted versus measured body",
        f"Fold {e['fold']} test take, cutoff t0 = {e['t0_s']:.2f} s (declared rule: first test take of this stroke, "
        "cutoff nearest 5.0 s). Body-centred metres: the hips face +x at t0. The player never appeared in training.",
        LABEL,
        "numbers: data/examples.npz · real measured joints vs network output; no illustrative articulation",
    )
    return fig


def make_all(run: Path) -> list[Path]:
    style.apply()
    made = {}
    for name, fn in (
        ("mo_fig1_data", fig_data),
        ("mo_fig2_training", fig_training),
        ("mo_fig3_horizon", fig_horizon),
        ("mo_fig4_joints", fig_joints),
        ("mo_fig5_strokes", fig_strokes),
        ("mo_fig6_storyboard", fig_storyboard),
    ):
        fig = fn(run)
        if fig is not None:
            made[name] = save_fig(fig, run / "figures" / name, 150)
    build_report(run, made)
    return [p for v in made.values() for p in v]


def _m(met, m, kind, h):
    v = met[m].get(kind, {}).get(h)
    return f"{v[0]:.0f} mm [{v[1]:.0f}–{v[2]:.0f}]" if v else "n/a"


def build_report(run: Path, made: dict) -> Path:
    res = json.loads((run / "metrics.json").read_text())
    met = res["metrics"]
    kind = "body shape (root-relative)"
    lines = [
        f"{m}: 0.2 s {_m(met, m, kind, '@0.2')} · 0.5 s {_m(met, m, kind, '@0.5')} · 1.0 s {_m(met, m, kind, '@1.0')}"
        for m in M
        if m in met
    ]
    roots = [
        f"{m}: 0.5 s {_m(met, m, 'root path (pelvis)', '@0.5')} · 1.0 s {_m(met, m, 'root path (pelvis)', '@1.0')}"
        for m in M
        if m in met
    ]
    sel = res["selected_by_validation"]
    tf = met.get(sel, {})
    intro = [
        (
            "What this does",
            (
                "A small transformer watches the last second of a tennis player's whole body (17 joints, "
                'measured by motion capture) and predicts every joint for the next second. It is the "player transformer": '
                "the body-motion counterpart of the ball forecasters."
            ),
        ),
        (
            "Data and honesty rules",
            (
                f"Tennis-MoCap: {res['audit']['files_used']} takes of {res['audit']['n_players']} league "
                f"players in a lab ({res['audit']['minutes']:.0f} min, {res['audit']['fps'][0]:.0f} Hz, measured). No ball, no opponent, "
                "not match play. Players are held out: 4 folds, so every player is tested exactly once by a model that never saw "
                f"them. Validation players choose the checkpoint. {res['windows_skipped_glitch_rule']} windows were skipped by the "
                "declared glitch rule (a joint faster than 25 m/s). Uncertainty intervals resample whole takes."
            ),
        ),
        ("Body-shape error on new players (mean [95% interval])", "\n".join(lines)),
        ("Where the body goes (pelvis path)", "\n".join(roots)),
        (
            "Which network is shown",
            (
                f"Of the learned models, '{sel}' had the lowest mean validation loss "
                "(validation players only), so the example figures use it. The test numbers above were not used to choose."
            ),
        ),
        (
            "Plausibility",
            (
                f"{sel}: predicted bone lengths differ from the player's measured bones by "
                f"{tf.get('bone_length_error_mm', {}).get('@0.5', float('nan')):.1f} mm on average at 0.5 s and "
                f"{tf.get('bone_length_error_mm', {}).get('@1.0', float('nan')):.1f} mm at 1.0 s. The network is not told that bones "
                "are rigid; this checks whether it learned it."
            ),
        ),
        (
            "What this cannot tell you",
            (
                "Lab strokes repeated in series are more regular than match play; a real opponent "
                "and ball change what players do. Broadcast video gives 2D estimated poses, not markers. To use this on matches, "
                "the same model must be retrained or fine-tuned on poses detected in match footage, with the ball as an extra input."
            ),
        ),
    ]
    qa = {
        "mo_fig1_data": (
            "The data",
            "Seconds of measured motion per player and stroke.",
            "All measured (lab mocap).",
            "It shows coverage: who and which strokes the model can learn from. It says nothing about accuracy.",
        ),
        "mo_fig2_training": (
            "Training",
            "Mistake score per epoch for each fold and network.",
            "Measured during training; validation uses held-out players.",
            "It shows learning converged without using test players. It cannot show error in millimetres.",
        ),
        "mo_fig3_horizon": (
            "Error by horizon",
            "Average joint error for each method from 0.02 to 1.0 s ahead.",
            "Predictions scored against measured joints of people never seen in training.",
            "It shows when learning beats simple guesses. Lab motion only; not match play.",
        ),
        "mo_fig4_joints": (
            "Error by joint",
            "Root-relative error per joint at 0.5 s.",
            "Predictions vs measured joints.",
            "It shows which body parts carry the uncertainty (hands/wrists). It does not explain why.",
        ),
        "mo_fig5_strokes": (
            "Error by stroke and player",
            "Errors grouped by stroke type and by held-out player.",
            "Predictions vs measured joints.",
            "It shows whether the model generalises across strokes and people. 16 players is a small sample.",
        ),
        "mo_fig6_storyboard": (
            "One held-out forehand",
            (
                "Front and side views of the observed pose, the measured future and "
                "the forecast at +0.2, +0.5 and +1.0 s."
            ),
            "Black = observed; dotted grey = measured future revealed afterwards; blue = forecast.",
            (
                "It shows what an error of a few centimetres looks like on a real swing. One example is not "
                "a score; the example was chosen by a fixed rule before looking at the result."
            ),
        ),
    }
    entries = [
        {
            "png": made[k][0],
            "title": v[0],
            "qa": {
                "What am I looking at?": v[1],
                "Observed or predicted?": v[2],
                "What can it tell me, and what not?": v[3],
            },
        }
        for k, v in qa.items()
        if k in made
    ]
    return report.build_pdf(
        run / "report.pdf",
        "The player transformer: forecasting a tennis body",
        intro,
        entries,
        "REAL MOTION CAPTURE · " + run.name,
        page_png_dir=run / "report_pages",
    )
