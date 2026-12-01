# ------------------------------------------------------------
# diagnostics_figures.py — "what happens inside the model during training" figures,
# drawn ONLY from files a run saved (logs/, data/, training_summary.json):
#
#     python -m rogernet plot runs/m3_diagnostics/latest
#
# Each figure → <run>/figures/<name>.png (300 dpi) + .pdf + .caption.md, and one booklet
# <run>/figures/diagnostics_booklet.pdf (every figure followed by its explanation).
# Colour rules: coolwarm ONLY for signed quantities, always centred at 0 (blue = negative,
# red = positive); viridis for non-negative magnitudes (gradient sizes, update sizes, losses).
# Lines also differ by style/marker so nothing depends on colour alone.
# ------------------------------------------------------------

from __future__ import annotations

import csv
import itertools
import json
import textwrap
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors
from matplotlib.backends.backend_pdf import PdfPages

from rogernet.plotting import style

MODELS = {  # key: (label, colour, linestyle, marker)
    "transformer": ("transformer", "#0B3C8C", "-", "P"),
    "GRU": ("GRU", "#56B4E9", "-", "o"),
    "PINN": ("conditional PINN", "#D55E00", "-", "D"),
    "PINN_no_physics": ("PINN, physics weight 0 (ablation)", "#CC79A7", "--", "v"),
}
BASELINES = {
    "constant velocity": ("#E69F00", ":", "^"),
    "fitted physics (drag+gravity)": ("#009E73", "-.", "s"),
}
FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
SYN = "Synthetic experiment: simulated free flight (gravity + drag, no spin, no bounce)"
DPI = 300


# ---------------------------------------------------------------- helpers


def _read(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _cols(path: Path) -> dict[str, np.ndarray]:
    """CSV → {column: float array} (non-numeric cells become NaN)."""
    rows = _read(path)
    out = {}
    for k in rows[0]:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[k]))
            except ValueError:
                vals.append(np.nan)
        out[k] = np.asarray(vals)
    return out


def _smooth(y: np.ndarray, log: bool = True, frac: float = 1 / 60) -> np.ndarray:
    """Centred moving average over ~1/60 of the run (geometric mean when the axis is logarithmic).

    Only for drawing a readable trend line; the raw values are always drawn faintly underneath.
    """
    y = np.asarray(y, dtype=float)
    w = max(3, int(len(y) * frac) | 1)
    z = np.log(np.maximum(y, 1e-300)) if log else y
    k = np.ones(w)
    num = np.convolve(z, k, mode="same")
    den = np.convolve(np.ones_like(z), k, mode="same")      # fewer points near the ends: no edge bias
    out = num / den
    return np.exp(out) if log else out


def _bin_steps(M: np.ndarray, steps: np.ndarray, nb: int = 150, reduce=np.mean):
    """Average a (steps, modules) matrix over nb equal blocks of steps → (modules, nb), block edges."""
    edges = np.linspace(0, len(steps), min(nb, len(steps)) + 1).astype(int)
    B = np.stack([reduce(M[a:b], axis=0) for a, b in itertools.pairwise(edges)], axis=1)
    return B, steps[np.minimum(edges, len(steps) - 1)]


def _caption(question: str, read: str, colours: str, maths: str, healthy: str, cannot: str, data: str,
             measured: str = "") -> str:
    parts = [f"**Question:** {question}", f"**How to read it (axes):** {read}", f"**Colours:** {colours}",
             f"**What it means mathematically:** {maths}"]
    if measured:
        parts.append(f"**What this run measured:** {measured}")
    parts += [f"**What a healthy result looks like:** {healthy}", f"**What you cannot conclude from it:** {cannot}",
              f"**Numbers behind it:** {data}"]
    return "\n\n".join(parts)


def _save(fig, out: Path, name: str, caption: str) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    stem = out / name
    fig.savefig(stem.with_suffix(".png"), dpi=DPI)
    fig.savefig(stem.with_suffix(".pdf"))
    cap = stem.with_name(name + ".caption.md")
    cap.write_text(caption.strip() + "\n")
    plt.close(fig)
    return [stem.with_suffix(".png"), stem.with_suffix(".pdf"), cap]


def module_label(m: str) -> str:
    """Plain-language names for parameter groups ("layers")."""
    fixed = {"cls": "[CLS] summary token", "embed": "frame embedding", "head": "output head",
             "norm": "final layer-norm", "context": "PINN: context c projection",
             "field_in": "PINN head layer 1 (gets c and time τ)", "field_out": "PINN head output (r̂, v̂)"}
    if m in fixed:
        return fixed[m]
    p = m.split(".")
    if p[0] == "field_hidden":
        return f"PINN head layer {int(p[1]) + 2}"
    if p[0] == "gru":
        return f"GRU layer {int(p[1][1:]) + 1} {p[2]} weights"
    if p[0] == "encoder":
        rest = ".".join(p[3:])
        return f"block {int(p[2]) + 1} " + {
            "linear1": "feed-forward (in)", "linear2": "feed-forward (out)", "norm1": "layer-norm before attention",
            "norm2": "layer-norm before feed-forward", "self_attn": "attention (query/key/value)",
            "self_attn.out_proj": "attention output"}.get(rest, rest)
    return m


def _first(info: list[dict], model: str) -> dict:
    return next(i for i in info if i["model"] == model)


def _models_in(info: list[dict]) -> list[str]:
    return [m for m in MODELS if any(i["model"] == m for i in info)]


def _modules(run: Path, name: str) -> dict:
    d = np.load(run / "logs" / f"{name}_modules.npz")
    return {k: d[k] for k in d}


# ---------------------------------------------------------------- D01 loss curves


def d01_loss_curves(run: Path, out: Path, info: list[dict]) -> list[Path]:
    models = _models_in(info)
    style.apply()
    fig = plt.figure(figsize=(17, 10.5))
    gs = fig.add_gridspec(2, len(models), left=0.06, right=0.985, top=0.86, bottom=0.08, hspace=0.42, wspace=0.12)
    top = [fig.add_subplot(gs[0, i]) for i in range(len(models))]
    for ax in top[1:]:
        ax.sharey(top[0])
    bl = fig.add_subplot(gs[1, : len(models) // 2])
    br = fig.add_subplot(gs[1, len(models) // 2:])
    for ax, m in zip(top, models, strict=True):
        lab, c, _ls, mk = MODELS[m]
        for k, it in enumerate(i for i in info if i["model"] == m):
            st = _cols(run / "logs" / f"{it['name']}_steps.csv")
            ep = _cols(run / "logs" / f"{it['name']}_epochs.csv")
            x = st["step"] / it["steps_per_epoch"]
            ls = ["-", "--", ":"][k % 3]
            if k == 0:
                ax.plot(x, st["loss_data"], color=c, alpha=0.18, lw=0.4)
            ax.plot(x, _smooth(st["loss_data"]), color=c, lw=1.4, ls=ls, label=f"training, seed {it['seed']} (smoothed)")
            ax.plot(ep["epoch"] + 1, ep["val_data"], color="#1f2733", marker="o", ms=3, lw=0.9, ls=ls,
                    label=f"validation, seed {it['seed']}")
            ax.plot(it["best_epoch"] + 1, it["best_val_data_loss"], marker="*", ms=12, color="#b40426", zorder=5,
                    label="kept checkpoint (lowest validation)" if k == 0 else None)
            if k == 0:
                bl.plot(ep["epoch"] + 1, ep["val_data"], color=c, ls=MODELS[m][2], marker=mk, ms=3.5, lw=1.4,
                        label=lab)
                br.plot(ep["epoch"] + 1, ep["val_ade_m"], color=c, ls=MODELS[m][2], marker=mk, ms=3.5, lw=1.4,
                        label=lab)
        ax.set_yscale("log")
        ax.set_title(lab, fontsize=10.5)
        ax.set_xlabel("epoch (passes over the training windows)")
        ax.grid(alpha=0.25, which="both")
    top[0].legend(fontsize=7, loc="upper right")
    top[0].set_ylabel("data loss (mean squared error,\nnormalised units, log scale)")
    for ax, ttl, yl in ((bl, "validation data loss, all models (seed 0)", "data loss (normalised, log)"),
                        (br, "validation forecast error in metres (seed 0)", "ADE over 0.02–0.5 s (m, log)")):
        ax.set_yscale("log")
        ax.set_title(ttl, fontsize=10.5)
        ax.set_xlabel("epoch")
        ax.set_ylabel(yl)
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=8)
    style.frame(fig, "Did each network learn, and did it also improve on flights it never trained on?",
                "Top: the same mistake score (future-position data loss) for every model; faint = every training batch "
                "(seed 0), lines = smoothed, black dots = validation after each epoch. Bottom: all models together.",
                "synthetic", SYN + ". PINN rows show only their DATA term here; physics terms are in figure D02.")
    best = {m: _first(info, m) for m in models}
    meas = "; ".join(f"{MODELS[m][0]}: lowest validation data loss {best[m]['best_val_data_loss']:.4f} at epoch "
                     f"{best[m]['best_epoch'] + 1} of {best[m]['epochs_run']} (seed 0)" for m in models)
    cap = _caption(
        "Did the mistake score go down during training, and did it also go down on validation flights the networks "
        "never trained on?",
        "x = epoch (one pass over all training windows). y = data loss, log scale: every step up the axis is ×10. "
        "Faint jagged line = loss on each training batch of 64 windows; solid/dashed/dotted lines = smoothed training "
        "loss for seeds 0/1/2; black dots = validation loss after each epoch; red star = the epoch whose weights we "
        "keep. Bottom-left: validation data loss of all four models; bottom-right: the same models' validation error "
        "in metres (ADE = average distance between forecast and true position over the 0.5 s).",
        "each model has one colour, and line style/marker also differ, so colour is never the only cue.",
        "data loss = mean over detected future frames and x,y,z of (predicted − observed)², after dividing each axis by "
        "a typical size measured on training data. It is the SAME formula for all four models, so these curves are "
        "directly comparable. The kept checkpoint minimises validation data loss; test data are never used.",
        "training and validation curves fall together and then flatten; validation stays close to training (a large, "
        "growing gap would mean memorising training flights = overfitting); seeds end close to each other.",
        "the loss compares to NOISY observed futures (3 cm sensor noise), so it can never reach 0; a lower loss on "
        "synthetic data says nothing about real broadcast video; and loss values do not say WHY a model is better. "
        "Validation is used for choosing the checkpoint, so its value is slightly optimistic; the fair comparison is "
        "on test flights (figure D11).",
        "`logs/<model>_seed<k>_steps.csv` (loss_data per step), `logs/<model>_seed<k>_epochs.csv` (val_data, "
        "val_ade_m), `training_summary.json`.", meas)
    return _save(fig, out, "diag01_loss_curves", cap)


# ---------------------------------------------------------------- D02 PINN loss terms


def d02_pinn_terms(run: Path, out: Path, info: list[dict]) -> list[Path]:
    models = [m for m in ("PINN", "PINN_no_physics") if any(i["model"] == m for i in info)]
    style.apply()
    fig, axes = plt.subplots(len(models), 4, figsize=(17, 4.4 * len(models) + 1.9), squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.985, top=1 - 1.25 / (4.4 * len(models) + 1.9), bottom=0.1,
                        hspace=0.5, wspace=0.28)
    names = {"data": "data loss (future positions)", "prefix": "prefix loss (pass through observed frames)",
             "physics": "physics residual loss (ODE)", "total": "total = weighted sum (what is minimised)"}
    for r, m in enumerate(models):
        it = _first(info, m)
        st = _cols(run / "logs" / f"{it['name']}_steps.csv")
        ep = _cols(run / "logs" / f"{it['name']}_epochs.csv")
        x = st["step"] / it["steps_per_epoch"]
        w = it["loss_weights"]
        val_total = sum(w[k] * ep[f"val_{k}"] for k in w)
        for col, key in enumerate(("data", "prefix", "physics", "total")):
            ax = axes[r, col]
            y = st["loss_total"] if key == "total" else st[f"loss_{key}"]
            ax.plot(x, y, color=MODELS[m][1], alpha=0.2, lw=0.4)
            ax.plot(x, _smooth(y), color=MODELS[m][1], lw=1.6, ls=MODELS[m][2], label="training (smoothed)")
            vy = val_total if key == "total" else ep[f"val_{key}"]
            ax.plot(ep["epoch"] + 1, vy, "o-", color="#1f2733", ms=3, lw=0.9, label="validation (fixed query times)")
            ax.set_yscale("log")
            ax.grid(alpha=0.25, which="both")
            wt = "" if key == "total" else f"   weight λ = {w[key]:g}"
            ax.set_title(f"{names[key]}{wt}", fontsize=9.2)
            ax.set_xlabel("epoch")
            if key == "physics" and w["physics"] == 0:
                ax.text(0.03, 0.04, "weight 0: measured, NOT trained on", transform=ax.transAxes, fontsize=8.5,
                        color="#b40426", weight="bold")
            if col == 0:
                ax.set_ylabel(f"{MODELS[m][0]}\nloss (dimensionless, log)")
                ax.legend(fontsize=7.5, loc="upper right")
    style.frame(fig, "Which part of the PINN's mistake score shrinks, and when?",
                "Each panel has its OWN y-axis because the three terms measure different things. Faint = every batch, "
                "solid = smoothed, black = validation after each epoch.", "synthetic",
                SYN + ". Seed 0. The physics residual is evaluated only inside free flight (no impacts in any window).")
    p = _first(info, "PINN")
    ep = _cols(run / "logs" / f"{p['name']}_epochs.csv")
    meas = (f"PINN seed 0, last epoch: validation data {ep['val_data'][-1]:.4f}, prefix {ep['val_prefix'][-1]:.4f}, "
            f"physics {ep['val_physics'][-1]:.4f} (first epoch: {ep['val_data'][0]:.3f}, {ep['val_prefix'][0]:.3f}, "
            f"{ep['val_physics'][0]:.3f}).")
    if "PINN_no_physics" in models:
        e2 = _cols(run / "logs" / f"{_first(info, 'PINN_no_physics')['name']}_epochs.csv")
        meas += (f" Ablation (physics weight 0): physics residual {e2['val_physics'][-1]:.3f} at the end, i.e. "
                 f"{e2['val_physics'][-1] / max(ep['val_physics'][-1], 1e-12):.0f}× the PINN's.")
    cap = _caption(
        "The PINN is trained on three goals at once. Which ones does it actually get better at?",
        "x = epoch. y = each loss term on a log scale (×10 per major tick); every panel has its own y-axis because the "
        "terms have different meanings and sizes. Columns: data loss (future positions vs. noisy observed future), "
        "prefix loss (the curve must pass through the frames the sensor saw before 'now'), physics residual loss (how "
        "badly the predicted motion breaks Newton's law for a flying ball), and the weighted total the optimiser "
        "minimises. Top row: the PINN; bottom row: the identical network trained with physics weight 0 (the physics "
        "residual is still measured, but it does not influence training).",
        "model colour + line style; black dots = validation. No colour scale.",
        "the network outputs a position r̂(t) and velocity v̂(t) at any time t. The physics residual asks two "
        "questions at random times: is dr̂/dt equal to v̂ (\"does the position change at the speed you claim\"), and is "
        "dv̂/dt equal to g − k|v̂|v̂ (\"does the velocity change exactly as gravity + air drag say\")? The loss is the "
        "mean of both squared mismatches in normalised units (see models/pinn.py for the chain rule). total = 1·data "
        "+ λ_prefix·prefix + λ_physics·physics.",
        "all three terms fall. The physics term of the PINN should end far below the ablation's. Validation and "
        "training stay close (validation uses fixed, evenly spaced query times, so it is smoother).",
        "a small physics residual does NOT prove an accurate forecast: a ball path that obeys physics perfectly but "
        "starts with the wrong speed has zero residual and a large error. The terms are in different units, so "
        "comparing their heights across panels is meaningless; and λ = 1 was a starting choice, not tuned.",
        "`logs/PINN_seed0_steps.csv` (loss_data, loss_prefix, loss_physics, loss_total), "
        "`logs/PINN_seed0_epochs.csv` (val_*), same for `PINN_no_physics_seed0`; weights in "
        "`training_summary.json` and `physics_scales.json`.", meas)
    return _save(fig, out, "diag02_pinn_loss_terms", cap)


# ---------------------------------------------------------------- D03 clipping


def d03_clipping(run: Path, out: Path, info: list[dict]) -> list[Path]:
    models = _models_in(info)
    style.apply()
    fig, axes = plt.subplots(1, len(models), figsize=(17, 6.2), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.79, bottom=0.13, wspace=0.07)
    meas = []
    for ax, m in zip(axes, models, strict=True):
        it = _first(info, m)
        st = _cols(run / "logs" / f"{it['name']}_steps.csv")
        clip = it["config"]["grad_clip"]
        ax.plot(st["step"], st["grad_norm_pre_clip"], color="#7f7f7f", alpha=0.25, lw=0.4)
        ax.plot(st["step"], _smooth(st["grad_norm_pre_clip"]), color=MODELS[m][1], lw=1.8,
                label="before clipping (smoothed)")
        ax.plot(st["step"], _smooth(st["grad_norm_post_clip"]), color="#1f2733", lw=1.4, ls="--",
                label="after clipping (measured, smoothed)")
        ax.axhline(clip, color="#b40426", lw=1, ls=":", label=f"clipping cap = {clip:g}")
        frac = float(np.mean(st["clipped"]))
        others = [float(np.mean(_cols(run / "logs" / f"{i['name']}_steps.csv")["clipped"]))
                  for i in info if i["model"] == m and i["seed"] != it["seed"]]
        q = len(st["step"]) // 4
        early, late = float(np.mean(st["clipped"][:q])), float(np.mean(st["clipped"][-q:]))
        ax.text(0.03, 0.04, f"steps clipped: {100 * frac:.1f}%\nfirst quarter {100 * early:.0f}% · "
                f"last quarter {100 * late:.0f}%", transform=ax.transAxes, fontsize=8.5,
                bbox={"fc": "white", "ec": "#c7cdd4", "alpha": 0.9})
        meas.append(f"{MODELS[m][0]}: {100 * frac:.1f}% of steps clipped (seed 0; other seeds "
                    + ", ".join(f"{100 * o:.1f}%" for o in others) + ")")
        ax.set_yscale("log")
        ax.set_title(MODELS[m][0], fontsize=10.5)
        ax.set_xlabel("training step (one batch of 64 windows)")
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=7.5, loc="upper right")
    axes[0].set_ylabel("total gradient norm ‖g‖ (log scale)")
    style.frame(fig, "How big are the gradient pushes, and how often does clipping cut them down?",
                "Grey = raw size every step; coloured = smoothed size before clipping; dashed black = size after "
                "clipping (what the optimiser actually received). Red dotted = the cap.", "synthetic",
                SYN + ". Seed 0. Gradients describe weight sensitivity, not ball motion.")
    cap = _caption(
        "How large is the total gradient at each training step, and how often does gradient clipping shrink it?",
        "x = training step. y = total gradient norm on a log scale. Grey = every step before clipping; coloured line "
        "= smoothed before clipping; dashed black = smoothed after clipping; red dotted line = the cap (1.0). The box "
        "gives the share of steps where the cap was hit.",
        "one colour per model; the cap is red and dotted. No colour scale.",
        "the gradient g is the list of ∂loss/∂w for every weight w. Its norm ‖g‖ = √(Σ g²) is one number for 'how "
        "steep is the loss here'. Clipping: if ‖g‖ > c, every component is multiplied by c/‖g‖, so the direction is "
        "kept and only the length is capped. 'After clipping' is measured from the gradients the optimiser used.",
        "large gradients early (big mistakes), then a smaller, steady level; clipping mostly in the first part of "
        "training. A sudden spike late in training would point to instability.",
        "a smaller gradient does NOT mean better predictions: it only says the loss is flat around the current "
        "weights (that also happens when a model is stuck). AdamW rescales each weight's step, so ‖g‖ is not the "
        "size of the actual weight change — see figure D06 for that. The PINN's gradient includes all three loss "
        "terms, so its size is not directly comparable with the single-term models.",
        "`logs/<model>_seed0_steps.csv`: grad_norm_pre_clip, grad_norm_post_clip, clipped.", "; ".join(meas) + ".")
    return _save(fig, out, "diag03_gradient_clipping", cap)


# ---------------------------------------------------------------- D04–D06 module heatmaps


def _stacked_heatmaps(run: Path, info: list[dict], quantity, vlabel: str, title: str, subtitle: str,
                      footer: str, cols: int = 1, col_titles=("",), quantity2=None):
    """One heatmap per model (stacked, height ∝ number of modules), shared log10 colour scale per column."""
    models = _models_in(info)
    mats = []
    for m in models:
        it = _first(info, m)
        d = _modules(run, it["name"])
        q = [quantity(d)] + ([quantity2(d)] if quantity2 else [])
        mats.append((m, d, q))
    nrows = [len(d["modules"]) for _, d, _ in mats]
    style.apply()
    H = 1.6 + 0.205 * sum(nrows) + 0.55 * len(models)
    fig = plt.figure(figsize=(17 if cols == 1 else 19, H))
    gs = fig.add_gridspec(len(models), cols, height_ratios=[n + 2.6 for n in nrows], left=0.2 if cols == 1 else 0.17,
                          right=0.9 if cols == 1 else 0.92, top=1 - 1.25 / H, bottom=0.55 / H + 0.04, hspace=0.55,
                          wspace=0.3)
    col_axes: list[list] = [[] for _ in range(cols)]
    lims = []
    for c in range(cols):
        allv = np.concatenate([q[c][np.isfinite(q[c]) & (q[c] > 0)].ravel() for _, _, q in mats])
        lims.append((np.percentile(np.log10(allv), 1), np.percentile(np.log10(allv), 99.5)))
    ims = [None] * cols
    for r, (m, d, q) in enumerate(mats):
        for c in range(cols):
            ax = fig.add_subplot(gs[r, c])
            col_axes[c].append(ax)
            Mb, _edges = _bin_steps(q[c], d["steps"])
            with np.errstate(divide="ignore"):
                L = np.log10(Mb)
            ims[c] = ax.imshow(L, aspect="auto", cmap="viridis", vmin=lims[c][0], vmax=lims[c][1],
                               extent=[d["steps"][0], d["steps"][-1], len(d["modules"]) - 0.5, -0.5],
                               interpolation="nearest")
            ax.set_yticks(range(len(d["modules"])))
            labels = [f"{module_label(str(mm))} [{int(n):,}]" for mm, n in zip(d["modules"], d["n_params"], strict=True)]
            ax.set_yticklabels(labels if c == 0 else [], fontsize=7)   # right column: same rows as the left
            ax.set_title(f"{MODELS[m][0]} (seed 0){col_titles[c]}", fontsize=10, loc="left")
            ax.set_xlabel("training step", fontsize=8.5)
            ax.tick_params(axis="x", labelsize=8)
    for c in range(cols):
        x0 = max(a.get_position().x1 for a in col_axes[c]) + 0.008
        cax = fig.add_axes([x0, 0.3, 0.008, 0.4])
        cb = fig.colorbar(ims[c], cax=cax)
        cb.set_label(vlabel[c] if isinstance(vlabel, tuple) else vlabel, fontsize=9)
    style.frame(fig, title, subtitle, "synthetic", footer)
    return fig, mats


def d04_layer_grads(run: Path, out: Path, info: list[dict]) -> list[Path]:
    fig, mats = _stacked_heatmaps(
        run, info, lambda d: np.sqrt(d["gpre"]), "log10 gradient norm ‖g_layer‖\n(dark = small, bright = large)",
        "Which layers receive the biggest gradient pushes, and how does that change?",
        "One row per layer (parameter count in brackets), one column per block of training steps. Brightness = size "
        "of that layer's gradient before clipping (viridis, log10). Shared colour scale for all models.",
        SYN + ". Gradients describe weight sensitivity, not ball motion, not attention.")
    meas = []
    for m, d, q in mats:
        g = q[0]
        late = g[-len(g) // 10:].mean(0)
        i = int(np.argmax(late))
        meas.append(f"{MODELS[m][0]}: largest late-training layer gradient = {module_label(str(d['modules'][i]))}")
    cap = _caption(
        "Inside each network, which layers get the largest gradient, and does that change as training goes on?",
        "x = training step (averaged in about 150 equal blocks). y = one row per layer (a 'layer' here = one group of "
        "weights, e.g. a feed-forward matrix + its bias), with its number of weights in brackets. Each cell = the "
        "average gradient norm of that layer in that block of steps, before clipping.",
        "viridis, non-negative magnitude on a log10 scale: dark purple = small, yellow = large; one step on the "
        "colour bar = ×10. The scale is shared by all four models.",
        "for layer ℓ with weights w_ℓ, the cell shows ‖∂L/∂w_ℓ‖ = √(Σ over its weights of (∂L/∂w)²), L = the total "
        "training loss of that batch.",
        "no row stuck at the dark end (a 'dead' layer that never learns) and no row exploding at the bright end; "
        "overall fading from left to right as the loss falls.",
        "big layers (many weights) get big norms just because they add up more numbers — figure D05 corrects for this. "
        "A bright row is not 'the important layer', and gradients are not attention. Size of a gradient is not the "
        "size of the weight change (Adam rescales it; see D06).",
        "`logs/<model>_seed0_modules.npz` (gpre = Σg² per layer per step; √ gives the norm), "
        "`logs/<model>_seed0_modules.json` (layer names, parameter counts).", "; ".join(meas) + ".")
    return _save(fig, out, "diag04_layer_gradient_heatmap", cap)


def d05_rms_grads(run: Path, out: Path, info: list[dict]) -> list[Path]:
    fig, mats = _stacked_heatmaps(
        run, info, lambda d: np.sqrt(d["gpre"] / d["n_params"][None, :]),
        "log10 RMS gradient per weight\n‖g_layer‖ / √(number of weights)",
        "Per weight, which layers are pushed hardest? (fair comparison across layer sizes)",
        "Same as D04, but each layer's gradient norm is divided by √(its number of weights): the typical gradient of "
        "ONE weight in that layer. Viridis, log10, shared scale.", SYN + ".")
    meas = []
    for m, d, q in mats:
        late = q[0][-len(q[0]) // 10:].mean(0)
        i, j = int(np.argmax(late)), int(np.argmin(late))
        meas.append(f"{MODELS[m][0]}: late training, per-weight gradient largest in "
                    f"{module_label(str(d['modules'][i]))}, smallest in {module_label(str(d['modules'][j]))} "
                    f"(ratio {late[i] / max(late[j], 1e-30):.0f}×)")
    cap = _caption(
        "Once we remove the effect of layer size, which layers' individual weights are pushed hardest?",
        "Same axes as D04. Each cell = root-mean-square (RMS) gradient of one weight in that layer, averaged over a "
        "block of steps.",
        "viridis, log10 magnitude: dark = small, yellow = large, ×10 per colour-bar step; shared by all models.",
        "RMS_ℓ = ‖∂L/∂w_ℓ‖ / √n_ℓ = √(mean over the layer's n_ℓ weights of (∂L/∂w)²). Dividing by √n_ℓ removes the "
        "growth of a norm with layer size: a layer with 4× more weights but the same typical gradient gets the same "
        "colour.",
        "similar colours across layers within about a factor of 10–100; no layer far darker than the rest for the "
        "whole run.",
        "a fairer size comparison still is not 'importance': a weight with a small gradient can matter a lot. Layer "
        "norms and biases behave differently from weight matrices. RMS gradients also ignore Adam's per-weight "
        "rescaling — D06 shows the steps actually taken.",
        "`logs/<model>_seed0_modules.npz` (gpre, n_params).", "; ".join(meas) + ".")
    return _save(fig, out, "diag05_rms_gradient_heatmap", cap)


def d06_updates(run: Path, out: Path, info: list[dict]) -> list[Path]:
    fig, mats = _stacked_heatmaps(
        run, info, lambda d: np.sqrt(d["upd"] / d["n_params"][None, :]),
        ("log10 RMS weight change per step\n‖Δw_layer‖ / √(number of weights)",
         "log10 relative update\n‖Δw_layer‖ / ‖w_layer‖"),
        "How much did each layer's weights ACTUALLY change at each step?",
        "Left: typical change of one weight per optimiser step (RMS). Right: the change relative to the layer's own "
        "size. Measured as weights-after minus weights-before, so it includes Adam, clipping and weight decay.",
        SYN + ". Seed 0.", cols=2, col_titles=(" — RMS step per weight", " — relative step"),
        quantity2=lambda d: np.sqrt(d["upd"] / np.maximum(d["par"], 1e-30)))
    meas = []
    for m, _d, q in mats:
        rel = q[1]
        meas.append(f"{MODELS[m][0]}: median relative update {np.median(rel[: len(rel) // 10]):.1e} in the first "
                    f"10% of steps, {np.median(rel[-len(rel) // 10:]):.1e} in the last 10%")
    cap = _caption(
        "How big were the weight changes the optimiser really made in each layer?",
        "x = training step (block-averaged). y = layers, as in D04. Left panel of each pair: RMS change of a single "
        "weight per step. Right: the layer's change divided by the layer's current size (‖Δw‖/‖w‖).",
        "viridis, non-negative, log10: dark = tiny changes, yellow = large changes; ×10 per colour-bar step. Each "
        "column has its own shared scale.",
        "Δw = w(after step) − w(before step), measured directly. With AdamW, Δw ≈ −lr·m/(√v+ε) − lr·λ·w, where m and "
        "v are running averages of the gradient and its square: Adam divides by the gradient's own typical size, so a "
        "tiny but consistent gradient can still produce a full-sized step. That is why D04/D05 and D06 can disagree.",
        "relative updates of roughly 10⁻⁴–10⁻² per step (a common rule of thumb is around 10⁻³), slowly shrinking; "
        "no layer frozen at the dark end; no bright bursts late in training.",
        "a big update does not mean an improvement — the step can go the wrong way; the update size is set largely "
        "by the learning rate and Adam, not by how wrong the model is. The 10⁻³ rule of thumb is a heuristic, not a law.",
        "`logs/<model>_seed0_modules.npz` (upd = Σ(Δw)² per layer per step, par = Σw² after the step, n_params).",
        "; ".join(meas) + ".")
    return _save(fig, out, "diag06_weight_updates", cap)


# ---------------------------------------------------------------- D07 data vs physics gradients


def d07_grad_split(run: Path, out: Path, info: list[dict]) -> list[Path]:
    p = _first(info, "PINN")
    st = _cols(run / "logs" / f"{p['name']}_steps.csv")
    d = _modules(run, p["name"])
    abl = next((i for i in info if i["model"] == "PINN_no_physics"), None)
    sa = _cols(run / "logs" / f"{abl['name']}_steps.csv") if abl else None
    lam = p["loss_weights"]["physics"]
    style.apply()
    fig = plt.figure(figsize=(18, 13.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.35], left=0.125, right=0.94, top=0.88, bottom=0.06,
                          hspace=0.32, wspace=0.62)
    ax = fig.add_subplot(gs[0, 0])
    for k, c, ls in (("data", "#0B3C8C", "-"), ("prefix", "#009E73", "-."), ("physics", "#D55E00", "--")):
        ax.plot(st["step"], _smooth(st[f"grad_norm_{k}"]), color=c, ls=ls, lw=1.6, label=f"‖g_{k}‖ (unweighted)")
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("gradient norm (log)")
    ax.set_title("size of each term's gradient (PINN)", fontsize=10)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[0, 1])
    ratio = lam * st["grad_norm_physics"] / st["grad_norm_data"]
    ax.plot(st["step"], ratio, color="#7f7f7f", alpha=0.2, lw=0.4)
    ax.plot(st["step"], _smooth(ratio), color="#D55E00", lw=1.8, label=f"PINN: λ‖g_phys‖/‖g_data‖ (λ={lam:g})")
    if sa is not None:
        ax.plot(sa["step"], _smooth(sa["grad_norm_physics"] / sa["grad_norm_data"]), color="#CC79A7",
                ls="--", lw=1.5, label="ablation: ‖g_phys‖/‖g_data‖ (would-be, λ=0 so not applied)")
    ax.axhline(1, color="#1f2733", lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("ratio (log; 1 = equal size)")
    ax.set_title("relative size: physics push vs data push", fontsize=10)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.5)
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(st["step"], st["cos_data_physics"], color="#7f7f7f", alpha=0.2, lw=0.4)
    ax.plot(st["step"], _smooth(st["cos_data_physics"], log=False), color="#D55E00", lw=1.8, label="PINN: cos(g_data, g_physics)")
    ax.plot(st["step"], _smooth(st["cos_data_prefix"], log=False), color="#009E73", lw=1.4, ls="-.", label="PINN: cos(g_data, g_prefix)")
    if sa is not None:
        ax.plot(sa["step"], _smooth(sa["cos_data_physics"], log=False), color="#CC79A7", lw=1.4, ls="--",
                label="ablation: cos(g_data, g_physics)")
    ax.axhline(0, color="#1f2733", lw=0.8)
    ax.set_ylim(-1, 1)
    ax.set_xlabel("training step")
    ax.set_ylabel("cosine similarity (−1 … +1)")
    ax.set_title("do the terms push in the same direction?", fontsize=10)
    ax.text(0.02, 0.96, "+1 = same direction\n 0 = unrelated (perpendicular)\n−1 = opposite (conflict)",
            transform=ax.transAxes, fontsize=7.5, va="top", color="#5b6472")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower right")
    # per-layer heatmaps (signed → coolwarm centred at 0)
    labels = [module_label(str(m)) for m in d["modules"]]
    cos_m = d["dot_data_physics"] / np.sqrt(np.maximum(d["g_data"] * d["g_physics"], 1e-60))
    Cb, _ = _bin_steps(cos_m, d["steps"])
    lr_m = np.log10(lam * np.sqrt(d["g_physics"]) / np.sqrt(np.maximum(d["g_data"], 1e-60)) + 1e-30)
    Rb, _ = _bin_steps(lr_m, d["steps"])
    ext = [d["steps"][0], d["steps"][-1], len(labels) - 0.5, -0.5]
    ax = fig.add_subplot(gs[1, 0:1])
    im = ax.imshow(Cb, aspect="auto", cmap="coolwarm", norm=mcolors.TwoSlopeNorm(0, -1, 1), extent=ext,
                   interpolation="nearest")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel("training step")
    ax.set_title("per layer: cos(g_data, g_physics)", fontsize=10, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("cosine: blue = opposite (−1)\nwhite = unrelated (0) · red = same (+1)", fontsize=8.5)
    ax = fig.add_subplot(gs[1, 2])
    vm = float(np.nanpercentile(np.abs(Rb), 99)) or 1.0
    im = ax.imshow(Rb, aspect="auto", cmap="coolwarm", norm=mcolors.TwoSlopeNorm(0, -vm, vm), extent=ext,
                   interpolation="nearest")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel("training step")
    ax.set_title("per layer: log10(λ‖g_physics‖ / ‖g_data‖)", fontsize=10, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("blue < 0: data push bigger\nred > 0: physics push bigger\n(±1 = 10× bigger)", fontsize=8.5)
    # bar chart: whole-run averages per layer
    ax = fig.add_subplot(gs[1, 1])
    q = len(d["steps"]) // 4
    y = np.arange(len(labels))
    early, late = np.nanmean(cos_m[:q], 0), np.nanmean(cos_m[-q:], 0)
    ax.barh(y - 0.2, early, height=0.4, color="#c7cdd4", edgecolor="#5b6472", label="first quarter of training")
    ax.barh(y + 0.2, late, height=0.4, color="#D55E00", edgecolor="#1f2733", hatch="//",
            label="last quarter of training")
    ax.axvline(0, color="#1f2733", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("mean cosine per layer")
    ax.set_title("same, averaged early vs late", fontsize=10, loc="left")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(alpha=0.25, axis="x")
    style.frame(fig, "Do the data loss and the physics loss pull the PINN's weights the same way?",
                "Top: sizes, relative size and alignment of the separately computed gradients. Bottom: the same per "
                "layer. Signed quantities use coolwarm centred at 0 (blue = negative, red = positive).", "synthetic",
                SYN + ". PINN seed 0; each term's gradient computed by its own backward pass at every step.")
    cos_all = st["cos_data_physics"]
    q = len(cos_all) // 4
    meas = (f"PINN seed 0: cos(g_data, g_physics) averaged {np.mean(cos_all[:q]):+.2f} in the first quarter and "
            f"{np.mean(cos_all[-q:]):+.2f} in the last quarter; median λ‖g_phys‖/‖g_data‖ = "
            f"{np.median(ratio[:q]):.2f} early and {np.median(ratio[-q:]):.2f} late; "
            f"cos(g_data, g_prefix) {np.mean(st['cos_data_prefix'][:q]):+.2f} early, "
            f"{np.mean(st['cos_data_prefix'][-q:]):+.2f} late.")
    cap = _caption(
        "The PINN is pulled by a data loss and a physics loss at the same time. How strong is each pull, and do they "
        "agree on which way to move the weights?",
        "Top-left: x = step, y = size of each term's own gradient (log, smoothed). Top-middle: the physics gradient "
        "(times its weight λ) divided by the data gradient; 1 = equally strong, 10 = physics 10× stronger. "
        "Top-right: cosine similarity between the two gradient directions. Bottom-left: the cosine for each layer "
        "over time; bottom-middle: the same averaged over the first and last quarter of training; bottom-right: "
        "per layer, log10 of the size ratio.",
        "signed quantities (cosine, log-ratio) use coolwarm with white exactly at 0: blue = negative (opposite "
        "directions / data push bigger), red = positive (same direction / physics push bigger). Lines differ by "
        "style as well as colour.",
        "for each loss term we run a separate backward pass and get g_data = ∂L_data/∂w and g_physics = ∂L_physics/∂w "
        "(unweighted). AdamW receives g = g_data + λ_prefix g_prefix + λ_physics g_physics (we test that the parts add "
        "up to the full gradient). cos = (g_data · g_physics)/(‖g_data‖‖g_physics‖): +1 same direction, 0 "
        "perpendicular, −1 opposite. In ~10⁵ dimensions, even small positive or negative cosines are meaningful.",
        "neither term permanently dwarfs the other (ratio not stuck far from 1 in either direction); cosine mostly "
        "near 0 or positive, so the physics term helps or at least does not fight the data. Persistent strongly "
        "negative cosines would mean the two goals conflict and λ is trading one off against the other.",
        "agreement of gradients does not show the physics makes forecasts better (that needs held-out errors, D11, "
        "and the λ=0 ablation). A cosine near 0 is the normal case for unrelated directions in high dimension, not a "
        "sign of a bug. The ablation's 'would-be' physics gradient is measured but never applied.",
        "`logs/PINN_seed0_steps.csv` (grad_norm_<term>, cos_<a>_<b>), `logs/PINN_seed0_modules.npz` (g_<term> = Σg² "
        "per layer, dot_<a>_<b> = per-layer dot products), same for `PINN_no_physics_seed0`.", meas)
    return _save(fig, out, "diag07_data_vs_physics_gradients", cap)


# ---------------------------------------------------------------- D08 residual heatmaps


def d08_residuals(run: Path, out: Path, info: list[dict]) -> list[Path]:
    R = dict(np.load(run / "data" / "residuals_PINN.npz"))
    A = dict(np.load(run / "data" / "residuals_PINN_no_physics.npz")) if \
        (run / "data" / "residuals_PINN_no_physics.npz").exists() else None
    fr_used = {(r["model"], float(r["fraction"])): int(r["step_used"]) for r in _read(run / "data" / "snapshot_fractions.csv")}
    t = R["t_s"]
    rows = (("res_r_m_s", 2, "dr̂/dt − v̂, height (z)", "m/s", 0.01),
            ("res_v_m_s2", 0, "dv̂/dt − a(v̂), along court (x): drag", "m/s²", 0.1),
            ("res_v_m_s2", 2, "dv̂/dt − a(v̂), height (z): gravity", "m/s²", 0.1))
    ncol = len(FRACTIONS) + (1 if A is not None else 0)
    style.apply()
    fig, axes = plt.subplots(3, ncol, figsize=(19, 12.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.055, right=0.92, top=0.86, bottom=0.07, hspace=0.32, wspace=0.08)
    meas = []
    n = R["res_r_m_s"].shape[1]
    for r, (key, ax_i, name, unit, lin) in enumerate(rows):
        panels = [R[key][f, :, :, ax_i] for f in range(len(FRACTIONS))]
        if A is not None:
            panels.append(A[key][-1, :, :, ax_i])
        vmax = float(np.percentile(np.abs(np.stack(panels)), 99.5))
        norm = mcolors.SymLogNorm(linthresh=lin, vmin=-vmax, vmax=vmax, base=10)
        for c, Z in enumerate(panels):
            ax = axes[r, c]
            im = ax.imshow(Z, aspect="auto", cmap="coolwarm", norm=norm, origin="lower", interpolation="nearest",
                           extent=[t[0], t[-1], -0.5, n - 0.5])
            ax.axvline(0, color="#1f2733", lw=1, ls="--")
            rms = float(np.sqrt(np.mean(Z ** 2)))
            if c < len(FRACTIONS):
                f = FRACTIONS[c]
                head = f"PINN at {int(100 * f)}% (step {fr_used.get(('PINN', f), '?')})"
            else:
                head = "ablation λ_phys=0 at 100%"
            ax.set_title(f"{head}\nRMS {rms:.3g} {unit}", fontsize=8.8)
            if r == 2:
                ax.set_xlabel("time relative to now, t0 (s)")
            if c == 0:
                ax.set_ylabel(f"{name}\nvalidation flights\n(slow → fast at top)", fontsize=8.8)
            if r == 0:
                ax.text(0.03, 0.97, "observed ←", transform=ax.transAxes, fontsize=7, va="top", color="#1f2733")
                ax.text(0.97, 0.97, "→ forecast", transform=ax.transAxes, fontsize=7, va="top", ha="right")
            if c in (0, len(FRACTIONS) - 1) or (A is not None and c == ncol - 1):
                meas.append(f"{name}: RMS {rms:.3g} {unit} ({head})")
        cax = fig.add_axes([0.93, 0.07 + (2 - r) * 0.272 + 0.02, 0.009, 0.21])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label(f"residual ({unit})\nblue < 0 · white = 0 · red > 0", fontsize=8)
        cb.ax.tick_params(labelsize=7)
    style.frame(fig, "Where, and how badly, does the PINN's predicted motion break the physics equations?",
                "Each row of pixels is one validation flight, left → right is time; white = obeys the equation "
                "exactly. Colours are symmetric-log: linear near 0, then each step = ×10.", "synthetic",
                SYN + ". Free flight only: no bounce or racket contact inside any window, so the flight equation "
                "applies everywhere shown.")
    cap = _caption(
        "At which moments, and in which direction, does the PINN's predicted ball motion disagree with Newton's law "
        "for a flying ball — and how does that change during training?",
        f"x = time relative to the forecast cutoff t0 (s); left of the dashed line is the observed prefix, right is "
        f"the 0.5 s forecast. y = {n} validation flights (one window each, cutoff about 0.3 s after the hit), sorted "
        f"from slowest (bottom) to fastest (top) ball speed. Columns = the PINN's weights at 0, 25, 50, 75 and 100% of "
        f"training, plus the λ_phys = 0 ablation at 100%. Rows: (1) position-velocity consistency in height, "
        f"(2) acceleration mismatch along the court, where drag acts, (3) acceleration mismatch in height, where "
        f"gravity acts.",
        "coolwarm, centred at 0 — a SIGNED quantity: white = exactly obeys the equation, red = the predicted value is "
        "too large (positive residual), blue = too small (negative). The scale is symmetric-logarithmic: linear "
        f"within ±{rows[0][4]} m/s (row 1) or ±{rows[1][4]} m/s² (rows 2–3), then each colour step = ×10. Colour "
        "limits are shared within a row so panels can be compared.",
        "residual_r = dr̂/dt − v̂ (m/s): does the predicted position change at the predicted speed? residual_v = "
        "dv̂/dt − (g − k|v̂|v̂) (m/s²): does the predicted velocity change exactly as gravity (g = 9.81 m/s² down) and "
        "quadratic drag say? Derivatives are exact (forward-mode through the network), not finite differences. A "
        "residual of +9.81 m/s² in row 3 would mean the model forgot gravity entirely.",
        "the colours fade to white from left to right across training, with no stripe that stays dark; the ablation "
        "panel stays strongly coloured (nothing taught it physics). Residuals in the forecast region (right) should "
        "be about as small as in the observed region (left).",
        "a small residual does NOT prove accurate predictions: a path that perfectly obeys physics but was launched "
        "with the wrong speed has zero residual and a large error (D11 checks accuracy separately). The equation "
        "itself is our simulator's model (no spin, no wind); on real video the true physics would differ. These are "
        f"{n} validation flights, not a statistical summary.",
        "`data/residuals_PINN.npz`, `data/residuals_PINN_no_physics.npz` (arrays fraction × flight × time × xyz), "
        "long format in `data/pinn_residuals.csv`; snapshot steps in `data/snapshot_fractions.csv`.",
        "; ".join(meas) + ".")
    return _save(fig, out, "diag08_physics_residual_heatmaps", cap)


# ---------------------------------------------------------------- D09 landscapes


def d09_landscapes(run: Path, out: Path, info: list[dict]) -> list[Path]:
    models = [m for m in _models_in(info) if (run / "data" / f"landscape_{m}.npz").exists()]
    linfo = json.loads((run / "data" / "landscape_info.json").read_text())
    style.apply()
    fig = plt.figure(figsize=(19, 11.6))
    meas = []
    w = 0.94 / len(models)
    for c, m in enumerate(models):
        L = dict(np.load(run / "data" / f"landscape_{m}.npz"))
        rows = _read(run / "data" / f"landscape_path_{m}.csv")
        path = [r for r in rows if r["step"] != "best_checkpoint"]
        best = next(r for r in rows if r["step"] == "best_checkpoint")
        a, b = L["alphas"], L["betas"]
        Z = L["surface_total"]
        pa = np.array([float(r["alpha"]) for r in path])
        pb = np.array([float(r["beta"]) for r in path])
        pz = np.array([float(r["loss_total"]) for r in path])
        off = np.array([float(r["off_plane_fraction"]) for r in path])
        lo = max(min(Z.min(), pz.min()), 1e-8)
        norm = mcolors.LogNorm(vmin=lo, vmax=Z.max())
        A_, B_ = np.meshgrid(a, b)
        ax = fig.add_axes([0.03 + c * w, 0.50, w * 0.98, 0.36], projection="3d")
        ax.plot_surface(A_, B_, np.log10(Z), facecolors=plt.cm.viridis(norm(Z)), rstride=1, cstride=1, linewidth=0,
                        antialiased=True, shade=False, alpha=0.92)
        ax.plot(pa, pb, np.log10(pz), color="#b40426", lw=2, zorder=10)
        ax.scatter([pa[0]], [pb[0]], [np.log10(pz[0])], marker="s", color="black", s=26)
        ax.scatter([pa[-1]], [pb[-1]], [np.log10(pz[-1])], marker="*", color="black", s=80)
        ax.set_xlabel("α (along d1)", fontsize=8)
        ax.set_ylabel("β (along d2)", fontsize=8)
        ax.set_zlabel("log10 training loss", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.view_init(elev=30, azim=-130)
        ax.set_title(MODELS[m][0] + (" (total = data+prefix+physics)" if m == "PINN" else
                                      " (total = data+prefix)" if m == "PINN_no_physics" else " (data loss)"),
                     fontsize=9.5)
        ax2 = fig.add_axes([0.045 + c * w, 0.08, w * 0.56, 0.33])
        lz = np.log10(Z)
        lev = np.linspace(np.log10(lo), lz.max(), 28)
        cs = ax2.contourf(A_, B_, lz, levels=lev, cmap="viridis")
        ax2.contour(A_, B_, lz, levels=lev[::3], colors="white", linewidths=0.4)
        ax2.plot(pa, pb, color="#b40426", lw=1.8, label="projected training path")
        ax2.plot(pa[0], pb[0], "ks", ms=6, label="initial weights (α=−1)")
        ax2.plot(pa[-1], pb[-1], "k*", ms=12, label="final weights (centre)")
        ax2.plot(float(best["alpha"]), float(best["beta"]), "wD", mec="black", ms=6, label="kept checkpoint")
        ax2.set_xlabel("α: along d1 = final − initial weights", fontsize=8)
        ax2.set_ylabel("β: along d2 (random, filter-normalised,\nperpendicular to d1, same length)", fontsize=7.5)
        ax2.tick_params(labelsize=7.5)
        ax2.set_title(f"top-down · path off-plane: median {100 * np.median(off[1:-1] if len(off) > 2 else off):.0f}%, "
                      f"max {100 * off.max():.0f}%", fontsize=8.5)
        if c == 0:
            ax2.legend(fontsize=7, loc="upper left")
        cax = fig.add_axes([0.045 + c * w + w * 0.58, 0.08, 0.007, 0.33])
        cb = fig.colorbar(cs, cax=cax, format="%.2f")
        cb.set_label("log10 training loss\ndark = small · yellow = large", fontsize=7.5)
        cb.ax.tick_params(labelsize=6.5)
        surf_at = float(Z[np.argmin(np.abs(b - pb[len(pb) // 2])), np.argmin(np.abs(a - pa[len(pa) // 2]))])
        meas.append(f"{MODELS[m][0]}: |d1| = {linfo[m]['norm_d1']:.2f}; loss {pz[0]:.3g} → {pz[-1]:.3g}; mid-training "
                    f"path loss {pz[len(pz) // 2]:.3g} vs slice height {surf_at:.3g} at its projection; median "
                    f"off-plane {100 * np.median(off[1:-1] if len(off) > 2 else off):.0f}%")
    style.frame(fig, "What does the loss look like around the trained weights, and how did training get there?",
                "A 2D slice through ~10⁵-dimensional weight space along two EXPLICIT directions. Red = the training "
                "path projected onto the slice, drawn at its TRUE measured loss.", "synthetic",
                SYN + ". Loss on a fixed set of 1024 TRAINING windows. A slice is not the whole landscape.")
    cap = _caption(
        "If we nudge the trained weights along two chosen directions, how does the training loss change — and what "
        "route did gradient descent take?",
        "α axis: steps along d1 = (final weights − initial weights); α = −1 is EXACTLY the initial weights, α = 0 the "
        "final weights (the centre of the slice). β axis: steps along d2, a random direction 'filter-normalised' "
        "(each row of each weight matrix scaled to the size of that row in the final weights; biases and layer-norm "
        "weights left unchanged), made perpendicular to d1 and given the same length as d1, so one unit on either "
        "axis is the same distance in weight space. Top: 3D surface, height = log10 of the loss. Bottom: the same "
        "seen from above with contour lines. Red line = the optimiser's path (≈60 saved snapshots) projected onto "
        "the plane; square = start, star = end, diamond = the kept (best-validation) checkpoint.",
        "viridis for this non-negative quantity: dark purple = small loss, yellow = large loss, logarithmic. (Loss "
        "is never negative, so a diverging blue–red scale is not used here.)",
        "slice: L(α, β) = loss(θ* + α·d1 + β·d2), θ* = final weights. Path: α_k = ⟨θ_k − θ*, d1⟩/‖d1‖², "
        "β_k = ⟨θ_k − θ*, d2⟩/‖d2‖². The off-plane percentage = the share of θ_k − θ* that points outside the "
        "drawn plane; the 3D path uses the loss measured at the true θ_k, so it can float above or below the "
        "surface. The PINN surfaces include its prefix and physics terms, so their heights are not comparable with "
        "the transformer/GRU surfaces.",
        "a bowl or valley around the star; the path running downhill from the square to the star; the kept "
        "checkpoint near the bottom. A smooth, wide basin is often associated with stable training.",
        "this is ONE 2D slice of a ~10⁵-dimensional landscape: a valley here can be a ridge in a direction not drawn, "
        "and a different random d2 gives a different picture. Mid-training weights lie largely OUTSIDE the plane (see "
        "the off-plane percentage), so the red path is a shadow, not the real route. 'Flatter' minima are not proven "
        "to forecast better. Directions and grid are saved, so the slice can be recomputed exactly.",
        "`data/landscape_<model>.npz` (alphas, betas, d1, d2, surface_<term> on the grid, train_subset indices), "
        "`data/landscape_path_<model>.csv` (α, β, off-plane fraction, measured losses per snapshot), "
        "`data/landscape_info.json` (direction definitions, seed, norms), weight snapshots in "
        "`checkpoints/<model>_seed0_snapshots.npz`.", "; ".join(meas) + ".")
    return _save(fig, out, "diag09_loss_landscapes", cap)


# ---------------------------------------------------------------- D10 progress


def d10_progress(run: Path, out: Path, info: list[dict]) -> list[Path]:
    rows = _read(run / "data" / "progress_examples.csv")
    ade = {(r["model"], float(r["fraction"])): r for r in _read(run / "data" / "progress_ade.csv")}
    models = [m for m in MODELS if any(r["model"] == m for r in rows)]
    ex = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["series"], r["model"], r["fraction"])
        ex[int(r["example"])][key].append(r)
    show = sorted(ex)[:2]
    xz = lambda rs: (np.array([float(r["x"]) if r["x"] else np.nan for r in rs]),
                     np.array([float(r["z"]) if r["z"] else np.nan for r in rs]))
    # fixed limits from what was observed + the truth (predictions may leave the panel)
    allx, allz = [], []
    for e in show:
        for k, rs in ex[e].items():
            if k[0] in ("observed prefix", "future truth"):
                x, z = xz(rs)
                allx += list(x[np.isfinite(x)])
                allz += list(z[np.isfinite(z)])
    xl = (min(allx) - 1.5, max(allx) + 1.5)
    zl = (min(0, min(allz) - 0.3), max(allz) + 0.8)
    style.apply()
    fig, axes = plt.subplots(len(models), len(FRACTIONS), figsize=(19, 3.3 * len(models) + 1.8), sharex=True,
                             sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.84, top=1 - 1.3 / (3.3 * len(models) + 1.8), bottom=0.07, hspace=0.38,
                        wspace=0.06)
    mk = ("o", "s")
    for r, m in enumerate(models):
        for c, f in enumerate(FRACTIONS):
            ax = axes[r, c]
            ax.axhline(0, color="#9aa3ad", lw=0.8)
            for j, e in enumerate(show):
                d = ex[e]
                obs = [q for q in d[("observed prefix", "", "")] if q["visible"] == "1"]
                x, z = xz(obs)
                ax.plot(x, z, mk[j], color="#1f2733", ms=2.6, label="observed prefix (noisy)" if j == 0 else None)
                x, z = xz(d[("future truth", "", "")])
                ax.plot(x, z, color="#1f2733", lw=1.8, ls=(0, (4, 2)), label="true future (revealed later)" if j == 0 else None)
                fk = next((k for k in d if k[0] == f"{m} forecast" and float(k[2]) == f), None)
                if fk:
                    x, z = xz(d[fk])
                    ax.plot(x, z, color=MODELS[m][1], lw=1.9, marker=mk[j], ms=3, markevery=6,
                            label="forecast (25 future frames)" if j == 0 else None)
                ck = next((k for k in d if k[0] == f"{m} continuous curve" and float(k[2]) == f), None)
                if ck:
                    x, z = xz(d[ck])
                    ax.plot(x, z, color=MODELS[m][1], lw=0.9, ls=":", label="PINN continuous curve r̂(t)" if j == 0 else None)
            a = ade.get((m, f))
            ttl = f"{int(100 * f)}% (step {a['step']})" if a else f"{int(100 * f)}%"
            if a:
                ttl += f" · val ADE {float(a['ADE_m']):.2f} m"
            ax.set_title(ttl, fontsize=8.8)
            ax.set_xlim(*xl)
            ax.set_ylim(*zl)
            ax.grid(alpha=0.2)
            if c == 0:
                ax.set_ylabel(f"{MODELS[m][0]}\nheight z (m)", fontsize=9)
            if r == len(models) - 1:
                ax.set_xlabel("x along the court (m)")
    _handles, labels = {}, {}
    for ax in axes.ravel():
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            labels.setdefault(lab, h)
    fig.legend(list(labels.values()), list(labels), loc="center left", bbox_to_anchor=(0.845, 0.5), fontsize=8.5,
               frameon=False)
    n_prog = next(iter(ade.values()))["n_windows"]
    style.frame(fig, "How did the forecasts of the same flights change as training went on?",
                "Side view (x along the court vs height) of two validation flights (circles / squares). Columns = "
                "weights at 0, 25, 50, 75 and 100% of training; lines leaving the panel were clipped.", "synthetic",
                SYN + f". ADE in each title = average error over the same {n_prog} validation windows at that moment.")
    meas = "; ".join(f"{MODELS[m][0]}: val ADE " + " → ".join(f"{float(ade[(m, f)]['ADE_m']):.2f}" for f in FRACTIONS
                                                                 if (m, f) in ade) + " m" for m in models)
    cap = _caption(
        "What did each network actually predict for the same two flights at the start, a quarter, half, three "
        "quarters and the end of training?",
        "x = position along the court (m), y = height (m), seen from the side; the grey line is the ground. Each "
        "panel shows two validation flights: black dots/squares = the noisy observed 0.4 s, dashed black = the true "
        "next 0.5 s (hidden from the model), coloured line = the forecast. For the PINN a thin dotted line shows its "
        "continuous curve r̂(t), which also runs back through the observed part. Rows = models, columns = training "
        "progress (snapshot step in the title). All panels share the same axes.",
        "one colour per model; flights differ by marker shape (circle vs square).",
        "100% = the weights after the last training step (not the kept checkpoint). 'val ADE' = average distance "
        "between forecast and truth over the 0.5 s, averaged over the same fixed validation windows for every "
        "panel, so the numbers can be compared across columns and rows.",
        "the coloured line moves from a random guess (0%) onto the dashed truth; the ADE in the titles falls and "
        "levels off.",
        "two flights are examples, not statistics — the ADE numbers and figure D11 are the evidence. These are "
        "validation flights; the kept checkpoint and the test comparison are separate. At 0% the network is random, "
        "so its initial shape means nothing.",
        "`data/progress_examples.csv` (prefix, truth, forecasts, PINN curves per snapshot), `data/progress_ade.csv`, "
        "`data/snapshot_fractions.csv`.", meas + ".")
    return _save(fig, out, "diag10_training_progress_trajectories", cap)


# ---------------------------------------------------------------- D11 held-out comparison


def d11_comparison(run: Path, out: Path, info: list[dict]) -> list[Path]:
    curves = _read(run / "data" / "error_by_horizon.csv")
    metrics = _read(run / "data" / "metrics.csv")
    phys = _read(run / "data" / "physics_disagreement.csv")
    counts = json.loads((run / "metrics.json").read_text())["counts"]
    methods = [m for m in MODELS if any(r["method"] == m for r in metrics)] + list(BASELINES)
    sty = {m: (MODELS[m][1], MODELS[m][2], MODELS[m][3], MODELS[m][0]) for m in MODELS} | \
          {m: (*BASELINES[m], m) for m in BASELINES}
    style.apply()
    fig = plt.figure(figsize=(19, 7.4))
    gs = fig.add_gridspec(1, 3, left=0.05, right=0.985, top=0.79, bottom=0.12, wspace=0.27, width_ratios=[1.1, 1.2, 1])
    ax = fig.add_subplot(gs[0, 0])
    for m in methods:
        c, ls, mk, lab = sty[m]
        rs = [r for r in curves if r["condition"] == "nominal" and r["method"] == m]
        seeds = sorted({r["seed"] for r in rs})
        for k, s in enumerate(seeds):
            q = [r for r in rs if r["seed"] == s]
            t = np.array([float(r["t_s"]) for r in q])
            y = np.array([float(r["mean_err_m"]) for r in q])
            if k == 0:
                ax.fill_between(t, [float(r["ci_lo"]) for r in q], [float(r["ci_hi"]) for r in q], color=c, alpha=0.15)
                ax.plot(t, y, color=c, ls=ls, marker=mk, markevery=4, ms=4, lw=1.6, label=lab)
            else:
                ax.plot(t, y, color=c, ls=ls, lw=0.7, alpha=0.6)
    ax.set_yscale("log")
    ax.set_xlabel("forecast horizon: time after t0 (s)")
    ax.set_ylabel("mean distance error (m, log)")
    ax.set_title(f"nominal test: error vs horizon ({counts['eval_nominal']['trajectories']} flights)", fontsize=10)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.5, loc="lower right")
    ax = fig.add_subplot(gs[0, 1])
    conds = ["nominal", "stress", "regime"]
    cname = {"nominal": "nominal test", "stress": "noisier sensor,\n35% missed frames", "regime": "new regime:\nsteep lobs"}
    width = 0.8 / len(methods)
    for i, m in enumerate(methods):
        c, ls, mk, lab = sty[m]
        for j, cd in enumerate(conds):
            rs = [r for r in metrics if r["condition"] == cd and r["method"] == m and r["horizon_s"] == "0.5"]
            for k, r in enumerate(rs):
                x = j + (i - (len(methods) - 1) / 2) * width + (k - (len(rs) - 1) / 2) * width * 0.25
                y = float(r["ADE_m"])
                ax.errorbar(x, y, yerr=[[y - float(r["ADE_lo"])], [float(r["ADE_hi"]) - y]], fmt=mk, color=c,
                            ms=4.5, lw=1, capsize=1.5, label=lab if (j == 0 and k == 0) else None)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([cname[c] for c in conds], fontsize=8.5)
    ax.set_yscale("log")
    ax.set_ylabel("ADE over 0.5 s (m, log)")
    ax.set_title("ADE@0.5 s per held-out condition (one marker per seed, 95% CI)", fontsize=10)
    ax.grid(alpha=0.25, which="both", axis="y")
    ax = fig.add_subplot(gs[0, 2])
    for m in methods:
        c, ls, mk, lab = sty[m]
        for r in (r for r in phys if r["condition"] == "nominal" and r["method"] == m):
            met = next(q for q in metrics if q["condition"] == "nominal" and q["method"] == m and q["seed"] == r["seed"]
                       and q["horizon_s"] == "0.5")
            ax.errorbar(float(r["rms_m_s2"]), float(met["ADE_m"]),
                        xerr=[[float(r["rms_m_s2"]) - float(r["ci_lo"])], [float(r["ci_hi"]) - float(r["rms_m_s2"])]],
                        fmt=mk, color=c, ms=6, lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("physics disagreement of the predicted path (RMS, m/s², log)")
    ax.set_ylabel("ADE over 0.5 s (m, log)")
    ax.set_title("obeying physics vs being accurate (nominal test)", fontsize=10)
    ax.grid(alpha=0.25, which="both")
    style.frame(fig, "On flights no model has seen, which forecaster is most accurate?",
                "Test flights only (never used for training or choosing checkpoints). Shaded band / error bars = 95% "
                "interval from resampling whole flights. Reference baselines in green/orange.", "synthetic",
                SYN + ". Same noisy prefix for every method; the fitted-physics baseline uses the drag constant "
                "estimated from TRAINING flights, exactly like the PINN's physics loss.")
    rank = sorted((np.mean([float(r["ADE_m"]) for r in metrics if r["condition"] == "nominal" and r["method"] == m
                             and r["horizon_s"] == "0.5"]), m) for m in methods)
    meas = "Nominal test ADE@0.5 s (mean over seeds): " + "; ".join(f"{sty[m][3]} {v:.3f} m" for v, m in rank)
    for cd in ("stress", "regime"):
        rk = sorted((np.mean([float(r["ADE_m"]) for r in metrics if r["condition"] == cd and r["method"] == m
                               and r["horizon_s"] == "0.5"]), m) for m in methods)
        meas += f". {cd}: best {sty[rk[0][1]][3]} {rk[0][0]:.3f} m, worst {sty[rk[-1][1]][3]} {rk[-1][0]:.3f} m"
    cap = _caption(
        "When tested on held-out flights, how accurate is each forecaster, how does it degrade further into the "
        "future, under a worse sensor and in a new kind of shot — and does obeying physics go together with accuracy?",
        "Left: x = how far ahead (s), y = average distance between forecast and true position (m, log); thick line "
        "+ band = seed 0 with a 95% interval, thin lines = other seeds. Middle: ADE over the whole 0.5 s for three "
        "held-out conditions (nominal test flights; the same flights seen by a noisier sensor that misses 35% of "
        "frames; steep lobs, a launch regime absent from training); one marker per training seed with its 95% "
        "interval. Right: each method/seed as one point: x = how strongly its predicted path breaks the "
        "gravity+drag equation, y = its ADE.",
        "one colour + line style + marker per method; networks in blue/orange/pink, baselines in green (fitted "
        "physics) and yellow-orange (constant velocity). No colour scale.",
        "ADE = mean over the 25 future frames of |predicted − true position|. Intervals: cluster bootstrap that "
        "resamples whole flights (windows from one flight are not independent). Physics disagreement: from each "
        "predicted path, velocity and acceleration by central differences (dt = 0.02 s), then RMS of "
        "a − (g − k|v|v) in m/s²; constant velocity scores about 9.8 because it ignores gravity.",
        "networks well below constant velocity at every horizon; error growing smoothly with horizon; seeds close "
        "together; modest degradation under stress and in the new regime. A physics-informed model should have low "
        "disagreement AND low error; the λ=0 ablation shows what the physics term adds.",
        "synthetic flights obey exactly the equation the PINN and the fitted-physics baseline assume, which favours "
        "them; real tennis adds spin, bounces and camera geometry. Low physics disagreement does not imply accuracy "
        "(the fitted-physics baseline is near 0 by construction, yet not error-free). With 3 seeds, seed spread is a "
        "rough indication only; the intervals describe variation across flights in this synthetic test set, not "
        "real-match performance.",
        "`data/metrics.csv` (ADE/FDE + CIs per condition/method/seed), `data/error_by_horizon.csv`, "
        "`data/physics_disagreement.csv`, raw forecasts in `data/predictions_<condition>.npz`.", meas + ".")
    return _save(fig, out, "diag11_heldout_comparison", cap)


# ---------------------------------------------------------------- booklet + entry point


def booklet(out: Path, names: list[str]) -> Path:
    """One PDF: each figure (top) followed by its full explanation (below / next page)."""
    path = out / "diagnostics_booklet.pdf"
    style.apply()
    with PdfPages(path) as pdf:
        for name in names:
            img = plt.imread(out / f"{name}.png")
            cap = (out / f"{name}.caption.md").read_text().replace("**", "")
            fig = plt.figure(figsize=(8.27, 11.69))
            h, w = img.shape[:2]
            fh = min(0.55, 0.96 * (h / w) * 8.27 / 11.69)
            ax = fig.add_axes([0.02, 0.98 - fh, 0.96, fh])
            ax.imshow(img)
            ax.axis("off")
            lines = []
            for para in cap.split("\n\n"):
                lines += textwrap.wrap(para, 112) + [""]
            y = 0.96 - fh
            per = 0.0118
            page_lines = int((y - 0.03) / per)
            fig.text(0.05, y, "\n".join(lines[:page_lines]), va="top", fontsize=7.3, family="DejaVu Sans",
                     color=style.INK, linespacing=1.25)
            pdf.savefig(fig)
            plt.close(fig)
            rest = lines[page_lines:]
            while rest:
                fig = plt.figure(figsize=(8.27, 11.69))
                n = int(0.92 / per)
                fig.text(0.05, 0.96, "\n".join(rest[:n]), va="top", fontsize=7.3, color=style.INK, linespacing=1.25)
                pdf.savefig(fig)
                plt.close(fig)
                rest = rest[n:]
    return path


def make_all(run: Path) -> list[Path]:
    run = Path(run).resolve()
    out = run / "figures"
    info = json.loads((run / "training_summary.json").read_text())
    made = []
    for f in (d01_loss_curves, d02_pinn_terms, d03_clipping, d04_layer_grads, d05_rms_grads, d06_updates,
              d07_grad_split, d08_residuals, d09_landscapes, d10_progress, d11_comparison):
        made += f(run, out, info)
    names = sorted({p.stem for p in made if p.suffix == ".png"})
    made.append(booklet(out, names))
    return made
