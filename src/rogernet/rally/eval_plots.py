# ------------------------------------------------------------
# eval_plots.py — static figures for the learned joint model, drawn ONLY from files saved in
# the run folder (logs/*.csv, data/*.csv, metrics.json, training_summary.json), then a PDF.
#
#   r3_fig1_training      training/validation mistake score (loss) per epoch + per-step loss
#   r3_fig2_horizon       error vs forecast horizon for Player A, Player B and the ball
#   r3_fig3_contact_split error before vs across a future racket contact
#   r3_fig4_calibration   are the model weights and spreads honest? (reliability + coverage)
#   r3_fig5_interaction   input-removal test: does Player B's forecast use the ball's history?
#   r3_fig6_backends      the same training step on MLX vs PyTorch MPS vs PyTorch CPU
# ------------------------------------------------------------

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rogernet.plotting import style  # noqa: E402
from rogernet.rally import report  # noqa: E402
from rogernet.rally.render import COL, save_fig  # noqa: E402

AG_LABEL = {"ball": "ball (3D)", "A": "Player A", "B": "Player B"}
METHOD_STYLE = {
    "transformer_k3": ("#0B3C8C", "-", "o", "joint transformer, K=3 (top-weight mode)"),
    "transformer_k1": ("#4C9BE8", "-", "^", "joint transformer, K=1"),
    "gru_k1": ("#8B5A9F", "-", "s", "GRU (small recurrent), K=1"),
    "constant velocity": ("#7f7f7f", "-", "x", "constant velocity"),
    "procedural (3 unweighted scenarios)": ("#2E8B57", "-", "D", "procedural, mean of 3 scenarios (subset)"),
}


def _rows(p: Path) -> list[dict]:
    with open(p) as fh:
        return list(csv.DictReader(fh))


def _ema(y, a=0.03):
    out, m = np.empty(len(y)), y[0]
    for i, v in enumerate(y):
        m = a * v + (1 - a) * m
        out[i] = m
    return out


def fig_training(run: Path):
    names = [p.name.replace("_epochs.csv", "") for p in sorted((run / "logs").glob("*_epochs.csv"))]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.2, wspace=0.22)
    for n in names:
        c, _ls, mk, lab = METHOD_STYLE.get(n, ("#333333", "-", "o", n))
        ep = _rows(run / "logs" / f"{n}_epochs.csv")
        e = np.array([float(r["epoch"]) for r in ep])
        axes[0].plot(e, [float(r["train_loss"]) for r in ep], color=c, ls="--", marker=mk, ms=4)
        axes[0].plot(e, [float(r["val_loss"]) for r in ep], color=c, ls="-", marker=mk, ms=4, label=lab)
        best = int(np.argmin([float(r["val_loss"]) for r in ep]))
        axes[0].scatter(e[best], float(ep[best]["val_loss"]), s=140, facecolor="none", edgecolor=c, lw=1.8, zorder=5)
        st = _rows(run / "logs" / f"{n}_steps.csv")
        y = np.array([float(r["loss"]) for r in st])
        axes[1].plot(np.arange(len(y)), y, color=c, alpha=0.12, lw=0.5)
        axes[1].plot(np.arange(len(y)), _ema(y), color=c, lw=1.6, label=lab)
    axes[0].set_xlabel("epoch (one pass over the training windows)")
    axes[0].set_ylabel("mistake score (loss, normalised units)")
    axes[0].set_title("per epoch: dashed = training, solid = validation; circle = kept checkpoint", fontsize=9.5)
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)
    axes[1].set_xlabel("training step (one batch of 256 windows)")
    axes[1].set_ylabel("training loss (faint = each step, line = smoothed)")
    axes[1].set_title("per step", fontsize=9.5)
    axes[1].grid(alpha=0.25)
    style.frame(fig, "Did the joint models learn, and when did we stop?",
                "Loss = joint mixture negative log-likelihood + ½ × best-mode squared error (normalised units; it can "
                "be negative because it is a log-density). Lower = better. The checkpoint with the lowest VALIDATION "
                "loss is kept; the test rallies are never used here.", "synthetic",
                "numbers: logs/*_epochs.csv, logs/*_steps.csv")
    return fig


def fig_horizon(run: Path):
    rows = _rows(run / "data" / "error_by_horizon.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.78, bottom=0.27, wspace=0.22)
    for ax, ag in zip(axes, ("A", "B", "ball"), strict=True):
        for meth, (c, ls, mk, lab) in METHOD_STYLE.items():
            r = [x for x in rows if x["method"] == meth and x["agent"] == ag]
            if not r:
                continue
            t = np.array([float(x["t_s"]) for x in r])
            ax.plot(t, [float(x["single_mean_err_m"]) for x in r], color=c, ls="-", marker=mk, markevery=10, ms=5,
                    label=lab)
            if r[0]["joint_best_mean_err_m"]:
                ax.plot(t, [float(x["joint_best_mean_err_m"]) for x in r], color=c, ls=":", lw=2,
                        label=lab.split(",")[0] + ", joint best-of-3 (same index)")
        for h in (0.2, 0.5, 1.0):
            ax.axvline(h, color="#bbbbbb", lw=0.8, ls="--")
        ax.set_title(AG_LABEL[ag], fontsize=11, color=COL.get(ag, "#222222"))
        ax.set_xlabel("forecast horizon: time after the cutoff (s)")
        ax.set_ylabel("mean distance error (m)")
        ax.grid(alpha=0.25)
        ax.set_ylim(bottom=0)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8.3, frameon=False, bbox_to_anchor=(0.5, 0.045))
    style.frame(fig, "How far off are the forecasts, the further ahead we look?",
                "Mean distance between forecast and simulated truth on held-out TEST rallies. Solid = one forecast "
                "per window; dotted = best of K=3 using the SAME candidate for both players and the ball (optimistic "
                "by construction). Procedural is scored on a subset of windows.", "synthetic",
                "numbers: data/error_by_horizon.csv · open-loop: no observation after the cutoff is used")
    return fig


def fig_contact_split(run: Path):
    rows = [r for r in _rows(run / "data" / "metrics.csv")
            if r["forecast"] == "single" and r["eval_set"] == ("procedural subset")]
    methods = [m for m in METHOD_STYLE if any(r["method"] == m for r in rows)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.78, bottom=0.27, wspace=0.22)
    w = 0.8 / len(methods)
    for ax, ag in zip(axes, ("A", "B", "ball"), strict=True):
        for i, m in enumerate(methods):
            c, _, _, lab = METHOD_STYLE[m]
            for j, (split, hatch) in enumerate((("no contact before h", ""), ("crosses ≥1 contact", "//"))):
                r = [x for x in rows if x["method"] == m and x["agent"] == ag and x["split"] == split
                     and float(x["horizon_s"]) == 1.0]
                if not r:
                    continue
                v, lo, hi = float(r[0]["ADE_m"]), float(r[0]["ADE_lo"]), float(r[0]["ADE_hi"])
                x = j + (i - (len(methods) - 1) / 2) * w
                ax.bar(x, v, w, color=c, hatch=hatch, edgecolor="white", label=lab if j == 0 else None)
                ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color="black", lw=0.8, capsize=2)
        ax.set_xticks([0, 1], ["no racket contact\nwithin 1.0 s", "crosses ≥ 1 racket\ncontact within 1.0 s (hatched)"])
        ax.set_ylabel("ADE over the 1.0 s horizon (m)")
        ax.set_title(AG_LABEL[ag], fontsize=11)
        ax.grid(alpha=0.25, axis="y")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, fontsize=8.3, frameon=False, bbox_to_anchor=(0.5, 0.045))
    style.frame(fig, "Is it harder to forecast across a future racket contact?",
                "Average error over the 1.0 s horizon, split by whether a TRUE racket contact happens inside it "
                "(the split uses truth only to group windows for scoring). Bars: same procedural-subset windows for "
                "every method; whiskers: 95% interval over rallies.", "synthetic", "numbers: data/metrics.csv")
    return fig


def fig_calibration(run: Path):
    met = json.loads((run / "metrics.json").read_text())["metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1, 1.5]})
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.25, wspace=0.25)
    ax = axes[0]
    cal = met["transformer_k3"]["all_test"].get("weight_calibration", {}).get("@1.0")
    if cal:
        b = np.array([[r[3], r[4], r[2]] for r in cal["bins"]])
        ax.plot([1 / 3, 1], [1 / 3, 1], color="#999999", ls="--", label="perfectly calibrated")
        ax.plot(b[:, 0], b[:, 1], color=METHOD_STYLE["transformer_k3"][0], marker="o", label="joint transformer K=3")
        for x, y, n in b:
            ax.annotate(f"n={int(n)}", (x, y), xytext=(4, -10), textcoords="offset points", fontsize=7)
        ax.set_title(f"mode weights at 1.0 s · ECE = {cal['ece']:.3f}", fontsize=10)
    ax.set_xlabel("model weight of the top mode (what the model claims)")
    ax.set_ylabel("how often the top mode was the best mode (what happened)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)
    ax = axes[1]
    models = [m for m in ("transformer_k3", "transformer_k1", "gru_k1") if m in met]
    labels, v50, v90 = [], [], []
    for m in models:
        cov = met[m]["all_test"]["spread_coverage_top_mode"]
        for h in ("@0.2", "@0.5", "@1.0"):
            for ag in ("A", "B", "ball"):
                labels.append(f"{m.replace('transformer', 'tf')} {ag} {h[1:]}s")
                v50.append(cov[h][ag]["50%"])
                v90.append(cov[h][ag]["90%"])
    x = np.arange(len(labels))
    ax.scatter(x, v50, marker="o", color="#4C9BE8", label="share inside the 50% circle")
    ax.scatter(x, v90, marker="s", color="#B2182B", label="share inside the 90% circle")
    ax.axhline(0.5, color="#4C9BE8", ls="--", lw=0.9)
    ax.axhline(0.9, color="#B2182B", ls="--", lw=0.9)
    ax.set_xticks(x, labels, rotation=90, fontsize=6.5)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("share of test windows")
    ax.set_title("spread: dots on the dashed lines = honest uncertainty circles", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.25, axis="y")
    style.frame(fig, "Are the model's weights and uncertainty circles honest?",
                "Left: reliability of the mode weights (points on the diagonal = calibrated). Right: how often the truth "
                "falls inside the top mode's 50% / 90% Gaussian circle (dashed = the promised rate). Below = "
                "over-confident, above = too cautious. Procedural scenarios have no weights, so no calibration exists.",
                "synthetic", "numbers: metrics.json (weight_calibration, spread_coverage_top_mode)")
    return fig


def fig_interaction(run: Path):
    rows = _rows(run / "data" / "input_removal.csv")
    conds = list(dict.fromkeys(r["hidden_history"] for r in rows))
    fig, ax = plt.subplots(figsize=(11, 5.4))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.22)
    w = 0.8 / len(conds)
    shades = ["#333333", "#E8C547", COL["A"], COL["B"]]
    hatches = ["", "..", "//", "\\\\"]
    for i, cnd in enumerate(conds):
        for j, ag in enumerate(("A", "B", "ball")):
            r = [x for x in rows if x["hidden_history"] == cnd and x["agent"] == ag][0]
            v, lo, hi = float(r["ADE1.0_single_m"]), float(r["lo"]), float(r["hi"])
            x = j + (i - (len(conds) - 1) / 2) * w
            ax.bar(x, v, w, color=shades[i % 4], hatch=hatches[i % 4], edgecolor="white",
                   label=f"hidden: {cnd}" if j == 0 else None)
            ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color="black", lw=0.8, capsize=2)
    ax.set_xticks([0, 1, 2], ["Player A forecast", "Player B forecast", "ball forecast"])
    ax.set_ylabel("ADE over 1.0 s (m), top-weight mode")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=8.5, ncol=4, loc="upper left")
    style.frame(fig, "Does the joint model use the other players and the ball? (input-removal test)",
                "We hide one object's whole 1.0 s history at TEST time (its current position is still the anchor) "
                "and re-measure each forecast. If hiding the ball makes the PLAYERS' forecasts worse, the model uses "
                "the ball to predict how players move: a learned interaction.", "synthetic",
                "numbers: data/input_removal.csv · attention maps are not used as evidence")
    return fig


def fig_backends(run: Path):
    tim = json.loads((run / "training_summary.json").read_text()).get("backend_timing", {})
    if not tim:
        return None
    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.subplots_adjust(left=0.25, right=0.95, top=0.74, bottom=0.2)
    names = list(tim)
    vals = [tim[n]["examples_per_s_steady"] for n in names]
    ax.barh(names, vals, color=["#0B3C8C", "#E69F00", "#8c8c8c"][: len(names)], hatch=["xx", "//", ""][: len(names)])
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:,.0f}", va="center", fontsize=9)
    ax.set_xlabel("training examples per second (higher = faster)")
    ax.invert_yaxis()
    ax.grid(alpha=0.25, axis="x")
    style.frame(fig, "Which backend should train the joint model on this Mac?",
                "Same joint transformer (K=3), same batches (256), same loss; steady-state speed of the 2nd short epoch "
                "(after compiling / warm-up). "
                "MLX trains; the weights are then evaluated in PyTorch on MPS.", "MEASURED ON THIS MAC",
                "numbers: training_summary.json (backend_timing)")
    return fig


def make_all(run: Path) -> list[Path]:
    style.apply()
    out = run / "figures"
    made = {}
    for name, fn in (("r3_fig1_training", fig_training), ("r3_fig2_horizon", fig_horizon),
                     ("r3_fig3_contact_split", fig_contact_split), ("r3_fig4_calibration", fig_calibration),
                     ("r3_fig5_interaction", fig_interaction), ("r3_fig6_backends", fig_backends)):
        fig = fn(run)
        if fig is not None:
            made[name] = save_fig(fig, out / name, 150)
    build_report(run, made)
    return [p for v in made.values() for p in v]


# ---------------------------------------------------------------- PDF


def _fmt(x):
    return "n/a" if x is None else f"{x:.2f}"


def build_report(run: Path, made: dict) -> Path:
    res = json.loads((run / "metrics.json").read_text())
    met = res["metrics"]
    d = res["data"]

    def ade(m, ag, h, kind="single|all", key="all_test"):
        try:
            return met[m][key][kind][ag][f"ADE@{h}"]
        except KeyError:
            return None

    lines = []
    for m in ("transformer_k3", "transformer_k1", "gru_k1", "constant velocity"):
        if m in met:
            lines.append(f"{METHOD_STYLE[m][3]}: ADE@0.5 s  A {_fmt(ade(m, 'A', 0.5))} m · B {_fmt(ade(m, 'B', 0.5))} m"
                         f" · ball {_fmt(ade(m, 'ball', 0.5))} m;  ADE@1.0 s  A {_fmt(ade(m, 'A', 1.0))} · "
                         f"B {_fmt(ade(m, 'B', 1.0))} · ball {_fmt(ade(m, 'ball', 1.0))} m")
    k3 = met.get("transformer_k3", {}).get("all_test", {})
    best = k3.get("joint best-of-3|all", {})
    nll = k3.get("nll_nats_per_agent_step", {}).get("@1.0")
    ece = k3.get("weight_calibration", {}).get("@1.0", {}).get("ece")
    proc = met.get("procedural (3 unweighted scenarios)", {}).get("procedural_subset", {})
    psub = res.get("procedural_subset", {})
    removal = {(r[0], r[1]): float(r[2]) for r in res["input_removal"]}
    rb = removal.get(("ball", "B")), removal.get(("nothing hidden", "B"))
    intro = [
        ("What this milestone does", "A small transformer reads the last 1.0 s of a (simulated) rally — the ball and "
         "BOTH players, from the same frames, with flags for missed detections — and predicts the next 1.0 s for all "
         "three at once. It outputs K = 3 complete joint futures (\"modes\"), each with a model weight and an "
         "uncertainty circle per agent. One mode is one coherent future: the ball and both players always come from "
         "the same mode."),
        ("Data (synthetic)", f"{sum(v['rallies'] for v in d['counts'].values())} simulated rallies (mean "
         f"{d['contacts_per_rally_mean']:.1f} racket contacts, {d['rally_duration_s_mean']:.1f} s). Whole rallies were "
         f"split into train/validation/test before cutting windows: windows {', '.join(f'{k} {v['windows']}' for k, v in d['counts'].items())}. "
         "Truth is exact because we simulated it; the models only ever see the noisy sensor copy."),
        ("Results on held-out test rallies (open-loop, single forecast)", "\n".join(lines)),
        ("Several futures", f"Joint best-of-3 (same candidate index for both players and the ball) ADE@1.0 s: "
         f"A {_fmt(best.get('A', {}).get('ADE@1.0'))} m, B {_fmt(best.get('B', {}).get('ADE@1.0'))} m, ball "
         f"{_fmt(best.get('ball', {}).get('ADE@1.0'))} m. Best-of-K is optimistic by construction, so we also report the "
         f"mixture's likelihood: NLL@1.0 s = {_fmt(nll[0] if nll else None)} nats per agent-step (lower = better), and "
         f"the weight calibration error ECE = {_fmt(ece)} (0 = perfectly calibrated). Model weights are labelled as "
         "model weights, not probabilities."),
        ("Procedural baseline", f"Scored on {psub.get('state_estimated')} of {psub.get('requested')} sampled test windows "
         "(the rest: the ball had just been hit, so its velocity could not be estimated from the prefix — reported, not "
         f"filled in). Mean-of-scenarios ADE@1.0 s: A {_fmt(proc.get('single|all', {}).get('A', {}).get('ADE@1.0'))}, "
         f"B {_fmt(proc.get('single|all', {}).get('B', {}).get('ADE@1.0'))}, ball "
         f"{_fmt(proc.get('single|all', {}).get('ball', {}).get('ADE@1.0'))} m. It shares the simulator's rules, so on "
         "synthetic data it is a reference for perfect rule-knowledge, not a fair learned competitor."),
        ("Interaction", f"Hiding the ball's history changes Player B's 1.0 s error from {_fmt(rb[1])} m to {_fmt(rb[0])} m "
         "(see the input-removal figure). A change means the model uses the ball to forecast the player."),
        ("Limits", "Synthetic only; positions only (no contacts/bounces/point ends from this model — the procedural "
         "rollout handles events); 1.0 s horizon; one training seed. Uncertainty grows sharply after a future racket "
         "contact because that is a new player decision."),
    ]
    q = {
        "r3_fig1_training": ("Training curves", "The mistake score (loss) of each model per epoch and per step.",
                             "All values are measured during training on synthetic data; nothing is predicted here.",
                             "It shows whether learning converged and which checkpoint was kept (lowest validation loss). "
                             "It cannot show accuracy in metres; see the next figures."),
        "r3_fig2_horizon": ("Error versus forecast horizon", "Average distance (m) between forecasts and truth, from 0.02 s "
                            "to 1.0 s after the cutoff, for Player A, Player B and the ball.",
                            "Forecasts are predicted from the prefix only (open-loop); the truth is the simulator's.",
                            "It shows how fast each method's error grows and whether learning beats the simple baselines. "
                            "It is synthetic evidence: it does not show performance on real matches."),
        "r3_fig3_contact_split": ("Before vs across a racket contact", "Error over 1.0 s for windows with and without a "
                                  "true racket contact inside the horizon.",
                                  "Forecasts are predictions; truth only decides which group a window belongs to.",
                                  "It shows that crossing a contact (a new player decision) is much harder. It cannot "
                                  "say which shot a real player would choose."),
        "r3_fig4_calibration": ("Calibration", "Left: claimed mode weight vs how often that mode was best. Right: how "
                                "often the truth lands inside the predicted 50% / 90% circles.",
                                "Both compare predicted uncertainty with what actually happened on test rallies.",
                                "It tells you whether the weights and circles can be trusted as stated. Good "
                                "calibration on synthetic data does not guarantee calibration on real tennis."),
        "r3_fig5_interaction": ("Input-removal test", "Each object's forecast error when one object's history is hidden.",
                                "All bars are forecasts scored against truth; only the inputs change.",
                                "A worse player forecast without the ball shows a learned ball→player interaction. It "
                                "does not explain HOW the model uses it."),
        "r3_fig6_backends": ("Training speed by backend", "Examples per second for the same training step on three "
                             "backends of this Mac.", "Measured timings, not predictions.",
                             "It justifies training in MLX. Short timings include warm-up; they do not promise the "
                             "duration of a longer run."),
    }
    entries = []
    for name, (title, a, b, c) in q.items():
        if name in made:
            entries.append({"png": made[name][0], "title": title,
                            "qa": {"What am I looking at?": a, "Observed or predicted?": b,
                                   "What can it tell me, and what not?": c}})
    lf = Path(res["learned_forecast"])
    for fname, title in (("court_overview", "Learned forecast: the three modes"),
                         ("storyboard_A", "Learned forecast: storyboard of the top-weight mode"),
                         ("comparison", "Learned forecast vs what really happened")):
        p = lf / "figures" / f"{fname}.png"
        if p.exists():
            entries.append({"png": p, "title": title, "qa": {
                "What am I looking at?": "The joint transformer's saved forecast for the same demo situation as the "
                "procedural demo (same rally, same cutoff), drawn by the same renderer.",
                "Observed or predicted?": "Solid = observed prefix; dashed = the network's modes, sorted by model "
                "weight; dotted grey (comparison only) = truth revealed after saving.",
                "What can it tell me, and what not?": "It shows what the network believes will happen over 1.0 s. "
                "This model does not predict contacts or bounces, so none are drawn; one example is not a score."}})
    return report.build_pdf(run / "report.pdf", "Rally Continuation R3: learned joint forecast", intro, entries,
                            "SYNTHETIC EXPERIMENT · " + run.name, page_png_dir=run / "report_pages")
