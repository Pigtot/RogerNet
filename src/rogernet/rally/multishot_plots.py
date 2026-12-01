# ------------------------------------------------------------
# multishot_plots.py — R4 figures (from the run folder's CSV/JSON only) + the R4 PDF.
#
#   r4_fig1_horizon        error vs horizon (0–3 s) per agent; + error by number of TRUE contacts crossed
#   r4_fig2_events         predicted vs true time of the next racket contact; location errors
#   r4_fig3_updated        open-loop vs updated (re-forecast every 0.5 s) — labelled separately
#   r4_fig4_shot_model     shot-model training curve + weight reliability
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

M = {"learned hybrid": ("#0B3C8C", "o", "learned hybrid (top-weight candidate)"),
     "procedural": ("#2E8B57", "D", "procedural (mean of 3 unweighted scenarios)"),
     "no decision (ball flies on, players stand)": ("#7f7f7f", "x", "reference: no decision (ball flies on, players stand)")}
AGL = {"A": "Player A", "B": "Player B", "ball": "ball (3D)"}


def _rows(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def fig_horizon(run: Path):
    rows = _rows(run / "data" / "error_by_horizon.csv")
    cr = _rows(run / "data" / "error_by_contacts_crossed.csv")
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.4))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.85, bottom=0.14, hspace=0.42, wspace=0.22)
    for col, a in enumerate(("A", "B", "ball")):
        ax = axes[0, col]
        for m, (c, mk, lab) in M.items():
            r = [x for x in rows if x["method"] == m and x["agent"] == a]
            t = np.array([float(x["t_s"]) for x in r])
            ax.plot(t, [float(x["single_mean_err_m"]) for x in r], color=c, marker=mk, markevery=15, ms=5, label=lab)
            if r and r[0]["joint_best3_mean_err_m"]:
                ax.plot(t, [float(x["joint_best3_mean_err_m"]) for x in r], color=c, ls=":", lw=2,
                        label=lab.split(" (")[0] + ": joint best-of-3 (same index)")
        ax.set_title(AGL[a], fontsize=11)
        ax.set_xlabel("time after the cutoff (s) — open-loop")
        ax.set_ylabel("mean distance error (m)")
        ax.grid(alpha=0.25)
        ax.set_ylim(bottom=0)
        ax2 = axes[1, col]
        labs = ["0", "1", "2", "3+"]
        w = 0.27
        for i, (m, (c, _, lab)) in enumerate(M.items()):
            vals = [next((float(x["single_mean_err_m"]) for x in cr if x["method"] == m and x["agent"] == a
                          and x["true_contacts_crossed"] == lb), np.nan) for lb in labs]
            ax2.bar(np.arange(4) + (i - 1) * w, vals, w, color=c, hatch=["", "//", ".."][i], edgecolor="white")
        ax2.set_xticks(np.arange(4), labs)
        ax2.set_xlabel("TRUE racket contacts between the cutoff and that moment")
        ax2.set_ylabel("mean distance error (m)")
        ax2.set_title(f"{AGL[a]}: grouped by contacts crossed", fontsize=9.5)
        ax2.grid(alpha=0.25, axis="y")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8.3, frameon=False, bbox_to_anchor=(0.5, 0.025))
    style.frame(fig, "How quickly do multi-shot rally forecasts become unreliable?",
                "Held-out test rallies, open-loop (nothing observed after the cutoff). Top: error vs time. Bottom: the "
                "same errors grouped by how many TRUE racket contacts lie between the cutoff and that moment (truth "
                "is used only for grouping). Every new contact is a new player decision.", "synthetic",
                "numbers: data/error_by_horizon.csv, data/error_by_contacts_crossed.csv")
    return fig


def fig_events(run: Path):
    rows = _rows(run / "data" / "first_contact_pairs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.2, wspace=0.25)
    ax = axes[0]
    for m, (c, mk, lab) in list(M.items())[:2]:
        r = [x for x in rows if x["method"] == m]
        ax.scatter([float(x["true_t_s"]) for x in r], [float(x["pred_t_s"]) for x in r], s=8, alpha=0.35,
                   color=c, marker=mk, label=f"{lab} (n={len(r)})")
    lim = [0, 3.0]
    ax.plot(lim, lim, color="black", ls="--", lw=1, label="perfect timing")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("TRUE time of the next racket contact after the cutoff (s)")
    ax.set_ylabel("PREDICTED time of the next contact (s)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    ax.set_title("timing of the next contact (pairs where both exist)", fontsize=10)
    ax = axes[1]
    bins = np.linspace(0, 4, 41)
    for m, (c, _, lab) in list(M.items())[:2]:
        v = [float(x["loc_err_m"]) for x in rows if x["method"] == m]
        ax.hist(v, bins=bins, histtype="step", lw=2, color=c, label=f"{lab}: median {np.median(v):.2f} m" if v else lab)
    ax.set_xlabel("distance between predicted and true contact point (m)")
    ax.set_ylabel("number of forecasts")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    ax.set_title("where the next contact happens", fontsize=10)
    style.frame(fig, "Do forecasts get the NEXT racket contact right (when and where)?",
                "Each dot pairs one forecast's first predicted contact with the first true contact after the same "
                "cutoff. Procedural: all 3 scenarios are shown; learned: its top-weight candidate.", "synthetic",
                "numbers: data/first_contact_pairs.csv · contacts missed or invented are counted in metrics.json")
    return fig


def fig_updated(run: Path):
    rows = _rows(run / "data" / "open_loop_vs_updated.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.78, bottom=0.25, wspace=0.22)
    for ax, a in zip(axes, ("A", "B", "ball"), strict=True):
        for m, (c, mk, lab) in list(M.items())[:2]:
            r = [x for x in rows if x["method"] == m and x["agent"] == a]
            t = [float(x["t_after_first_cutoff_s"]) for x in r]
            ax.plot(t, [float(x["open_loop_mean_err_m"]) for x in r], color=c, marker=mk, markevery=15,
                    label=f"{lab.split(' (')[0]}: OPEN-LOOP (one cutoff)")
            ax.plot(t, [float(x["updated_mean_err_m"]) for x in r], color=c, ls="--", lw=1.4,
                    label=f"{lab.split(' (')[0]}: UPDATED (re-forecast every 0.5 s)")
        for k in range(1, 6):
            ax.axvline(0.5 * k, color="#cccccc", lw=0.8, ls=":")
        ax.set_title(AGL[a], fontsize=11)
        ax.set_xlabel("time after the FIRST cutoff (s)")
        ax.set_ylabel("mean distance error (m)")
        ax.grid(alpha=0.25)
        ax.set_ylim(bottom=0)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.03))
    style.frame(fig, "Open-loop forecast versus an updated forecast",
                "Open-loop = predict the whole 3 s from one cutoff. Updated = receive new observations every 0.5 s "
                "(dotted lines) and predict again; at each moment the newest forecast is scored. They answer "
                "different questions: only the solid lines are open-loop results.", "synthetic",
                "numbers: data/open_loop_vs_updated.csv")
    return fig


def fig_shot(run: Path):
    met = json.loads((run / "metrics.json").read_text())["shot_model"]
    rows = _rows(run / "logs" / "shot_mdn_epochs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.2, wspace=0.25)
    ax = axes[0]
    e = [int(x["epoch"]) for x in rows]
    ax.plot(e, [float(x["train_nll"]) for x in rows], ls="--", color="#0B3C8C", label="training")
    ax.plot(e, [float(x["val_nll"]) for x in rows], color="#0B3C8C", label="validation")
    ax.axvline(met["best_epoch"], color="#B2182B", ls=":", label=f"kept checkpoint (epoch {met['best_epoch']})")
    ax.set_xlabel("epoch")
    ax.set_ylabel("negative log-likelihood (normalised units, lower = better)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)
    ax.set_title("shot model: mistake score while learning", fontsize=10)
    ax = axes[1]
    rel = np.array(met["weight_reliability"])
    ax.plot([1 / 3, 1], [1 / 3, 1], ls="--", color="#999999", label="perfectly calibrated")
    if len(rel):
        ax.plot(rel[:, 0], rel[:, 1], marker="o", color="#0B3C8C", label=f"shot model (ECE {met['weight_ece']:.3f})")
        for x, y, n in rel:
            ax.annotate(f"n={int(n)}", (x, y), xytext=(4, -10), textcoords="offset points", fontsize=7)
    ax.set_xlabel("weight of the top shot mode (model's claim)")
    ax.set_ylabel("how often that mode explained the true shot best")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)
    ax.set_title(f"test NLL {met['test_nll_nats_per_contact_m_s']:.2f} nats/contact (one-Gaussian reference "
                 f"{met['single_gaussian_reference_nll']:.2f})", fontsize=9.5)
    style.frame(fig, "Did the shot model learn how players hit, and are its weights honest?",
                "Left: learning curve (checkpoint chosen on validation contacts). Right: reliability of the mode "
                "weights on TEST contacts. Lower NLL than the one-Gaussian reference = it learned more than the "
                "average shot.", "synthetic", "numbers: logs/shot_mdn_epochs.csv, metrics.json (shot_model)")
    return fig


def make_all(run: Path) -> list[Path]:
    style.apply()
    made = {}
    for name, fn in (("r4_fig1_horizon", fig_horizon), ("r4_fig2_events", fig_events),
                     ("r4_fig3_updated", fig_updated), ("r4_fig4_shot_model", fig_shot)):
        made[name] = save_fig(fn(run), run / "figures" / name, 150)
    build_report(run, made)
    return [p for v in made.values() for p in v]


def _f(x, nd=2):
    if x is None:
        return "n/a"
    if isinstance(x, list | tuple):
        x = x[0]
    return f"{x:.{nd}f}"


def build_report(run: Path, made: dict) -> Path:
    met = json.loads((run / "metrics.json").read_text())
    ev, fde, rel = met["events"], met["fde"], met["unreliable_after_s(single no better than no-decision reference)"]
    sm = met["shot_model"]
    lines = []
    for m in ("learned hybrid", "procedural", "no decision (ball flies on, players stand)"):
        if m in fde:
            lines.append(f"{m}: error at 1 s  A {_f(fde[m].get('A', {}).get('FDE@1.0'))} m · B "
                         f"{_f(fde[m].get('B', {}).get('FDE@1.0'))} m · ball {_f(fde[m].get('ball', {}).get('FDE@1.0'))} m;"
                         f"  at 3 s  A {_f(fde[m].get('A', {}).get('FDE@3.0'))} · B {_f(fde[m].get('B', {}).get('FDE@3.0'))}"
                         f" · ball {_f(fde[m].get('ball', {}).get('FDE@3.0'))} m")
    evl = []
    for m in ("learned hybrid", "procedural"):
        e = ev[m]
        evl.append(f"{m}: next-contact timing error median {_f(e['timing_error_s_median_abs'])} s, location error "
                   f"median {_f(e['location_error_m_median'])} m, right hitter {_f(e['hitter_agreement'])} of pairs "
                   f"({e['first_contact_pairs']} pairs; {e['missed_true_contact']} true contacts missed, "
                   f"{e['predicted_contact_that_did_not_happen']} predicted that did not happen); point-end within 3 s "
                   f"right in {_f(e['point_end_accuracy'])} of forecasts; {_f(e['flags_per_candidate_mean'])} consistency "
                   "flags per candidate.")
    rl = "; ".join(f"{m}: " + ", ".join(f"{AGL[a]} {('after ' + _f(v, 2) + ' s') if v else 'never within 3 s'}"
                                        for a, v in rel[m].items()) for m in rel)
    intro = [
        ("What this milestone does", "Several complete rally continuations (K = 3) that cross up to three future racket "
         "contacts within 3 s. Each candidate is built step by step: current state from the observations → the ball "
         "flies (physics, explicit bounces) → who can reach it, when and where → both players move → at the contact a "
         "new outgoing ball velocity → repeat until the point ends or the limit is reached. The learned part is the "
         "SHOT MODEL (who hits how); flight is physics and running is a procedural model."),
        ("Results on held-out test rallies (open-loop)", "\n".join(lines)),
        ("Next racket contact and point end", "\n".join(evl)),
        ("When do long rollouts become unreliable?", "First horizon at which the single forecast is no better than the "
         "no-decision reference: " + rl + ". Uncertainty grows with every predicted contact, because each one is a new "
         "player decision."),
        ("Shot model", f"Trained on {sm['n_train_contacts']} simulated contacts (validation {sm['n_val_contacts']}). Test "
         f"NLL {_f(sm['test_nll_nats_per_contact_m_s'])} nats per contact vs {_f(sm['single_gaussian_reference_nll'])} for a "
         f"single Gaussian; weight ECE {_f(sm['weight_ece'], 3)}. Candidate weights are shot-model weights for the FIRST "
         "predicted shot only — not probabilities of the whole continuation."),
        ("Honest limits", "Synthetic only. The procedural baseline shares the simulator's rules (an upper-bound "
         "reference). The updated-forecast curve receives new observations and must not be read as open-loop. Volleys, "
         "serves, spin and net-cord continuations are excluded; players are points (no pose)."),
    ]
    qa = {
        "r4_fig1_horizon": ("Error versus horizon across contacts", "Mean distance between forecasts and truth for "
                            "each agent up to 3 s, and the same errors grouped by contacts crossed.",
                            "All curves are open-loop forecasts scored against simulated truth.",
                            "It shows when each method stops beating the no-decision reference. It cannot show "
                            "real-match behaviour."),
        "r4_fig2_events": ("Next-contact timing and location", "Predicted vs true time and place of the next racket "
                           "contact after the cutoff.", "Predicted contacts vs true contacts revealed afterwards.",
                           "It shows whether the event structure is right. Missed/invented contacts are counted "
                           "separately in the text, not in these dots."),
        "r4_fig3_updated": ("Open-loop vs updated", "Error when predicting once vs re-predicting every 0.5 s.",
                            "Open-loop uses no later observation; the updated forecast does (labelled).",
                            "It shows how much new observations help. The updated curve is not an open-loop result."),
        "r4_fig4_shot_model": ("The learned shot model", "Its learning curve and the reliability of its mode weights.",
                               "Measured on training/validation/test contacts (simulated).",
                               "It shows whether the network learned the shot distribution and whether its weights can be "
                               "read as stated. It does not show real players' choices."),
    }
    entries = [{"png": made[k][0], "title": v[0], "qa": {"What am I looking at?": v[1], "Observed or predicted?": v[2],
                                                         "What can it tell me, and what not?": v[3]}}
               for k, v in qa.items() if k in made]
    lf = Path(met["learned_forecast"]) / "figures"
    for fname, title in (("court_overview", "Learned hybrid: three candidate continuations"),
                         ("storyboard_A", "Storyboard · candidate A (top shot-model weight)"),
                         ("storyboard_B", "Storyboard · candidate B"), ("storyboard_C", "Storyboard · candidate C"),
                         ("view_3d", "Static 3D view of the three candidates"),
                         ("comparison", "What really happened (revealed after saving)")):
        if (lf / f"{fname}.png").exists():
            entries.append({"png": lf / f"{fname}.png", "title": title, "qa": {
                "What am I looking at?": "The learned-hybrid forecast for the same demo rally and cutoff as the "
                "procedural demo, drawn by the same renderer from the saved forecast file.",
                "Observed or predicted?": "Solid = observed before the cutoff; dashed = predicted (stars = predicted "
                "contacts, crosses = predicted bounces); dotted grey (comparison) = truth revealed after saving.",
                "What can it tell me, and what not?": "It shows three coherent futures that differ in the first "
                "predicted shot. Weights are shot-model weights for that first shot, not calibrated probabilities of "
                "the whole rally; one example is not a score."}})
    return report.build_pdf(run / "report.pdf", "Rally Continuation R4: across future contacts", intro, entries,
                            "SYNTHETIC EXPERIMENT · " + run.name, page_png_dir=run / "report_pages")
