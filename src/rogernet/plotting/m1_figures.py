# ------------------------------------------------------------
# m1_figures.py — Phase 1 figures, drawn ONLY from saved run files.
#
#   python -m rogernet plot runs/m1_synthetic/latest
#
# Each figure → <run>/figures/<name>.png + .pdf + .caption.md. The numbers
# behind it are the CSV/JSON files in <run>/data, <run>/logs, <run>/teaching.
# Figure numbers follow the brief's "required visuals" list.
# Colours: Okabe–Ito (colour-blind safe) + different line styles/markers so
# no information is carried by colour alone.
# ------------------------------------------------------------

from __future__ import annotations

import csv
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors

from rogernet.plotting import style

METHODS = {  # name: (colour, linestyle, marker)
    "last position": ("#8c8c8c", ":", "s"),
    "constant velocity": ("#E69F00", "--", "^"),
    "Kalman (gravity, no drag)": ("#CC79A7", "-.", "v"),
    "fitted physics (drag+gravity)": ("#009E73", "-", "D"),
    "GRU": ("#56B4E9", "-", "o"),
    "transformer": ("#0B3C8C", "-", "P"),
    "ORACLE true state+physics": ("#000000", (0, (1, 3)), ""),
}
SYN = "Synthetic experiment: simulated free flight (gravity + drag, no spin/bounce)"


def _read(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _ema(y: np.ndarray, a: float = 0.05) -> np.ndarray:
    out = np.empty_like(y)
    acc = y[0]
    for i, v in enumerate(y):
        acc = a * v + (1 - a) * acc
        out[i] = acc
    return out


def _court_lines_xy(ax) -> None:
    kw = {"color": "#5b6472", "lw": 0.8}
    for x in (-11.885, 11.885):
        ax.plot([x, x], [-5.485, 5.485], **kw)
    for y in (-5.485, 5.485, -4.115, 4.115):
        ax.plot([-11.885, 11.885], [y, y], **kw)
    for x in (-6.40, 6.40):
        ax.plot([x, x], [-4.115, 4.115], **kw)
    ax.plot([-6.40, 6.40], [0, 0], **kw)
    ax.plot([0, 0], [-6.4, 6.4], color="#1f2733", lw=1.6)
    ax.text(0.3, 6.0, "net", fontsize=8, color="#1f2733")


# ---------------------------------------------------------------- figure 1: timeline


def fig01_timeline(run: Path, out: Path) -> list[Path]:
    rows = _read(run / "data" / "example_windows.csv")
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["window"]][r["series"]].append(r)
    wins = list(by)
    style.apply()
    fig, axes = plt.subplots(len(wins), 2, figsize=(14, 4.4 * len(wins) + 1.2), squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.80, top=0.86, bottom=0.08, hspace=0.42, wspace=0.18)
    for row, wkey in enumerate(wins):
        d = by[wkey]
        pre = d["observed prefix"]
        t = np.array([float(r["t_rel_s"]) for r in pre])
        vis = np.array([r["visible"] == "1" for r in pre])
        xz = np.array([[float(r["x"]) if r["x"] else np.nan, float(r["z"]) if r["z"] else np.nan] for r in pre])
        for col, (xi, xlabel) in enumerate(((None, "time relative to now, t0 (s)"), (0, "x along the court (m)"))):
            ax = axes[row, col]
            X = (lambda s: np.array([float(r["t_rel_s"]) for r in s])) if xi is None else \
                (lambda s: np.array([float(r["x"]) for r in s]))
            Z = lambda s: np.array([float(r["z"]) for r in s])
            if xi is None:
                ax.axvspan(0, 0.5, color="#eef1f6", zorder=0)
                ax.axvline(0, color="#1f2733", lw=1.2, ls="--")
                ax.text(0.005, 0.97, "t0 = now (forecast cutoff)", transform=ax.get_xaxis_transform(),
                        fontsize=8, va="top")
                ax.text(0.25, 0.04, "FUTURE (hidden from models)", transform=ax.get_xaxis_transform(),
                        ha="center", fontsize=8, color="#5b6472")
                xs_obs = t[vis]
                miss_t = t[~vis]
                ax.plot(miss_t, np.full_like(miss_t, np.nanmin(xz[:, 1]) - 0.08), "x", color="#b40426", ms=7,
                        label="missed detection (no data)")
            else:
                xs_obs = xz[vis, 0]
            ax.plot(xs_obs, xz[vis, 1], "o", color="#1f2733", ms=4, label="observed (noisy) prefix")
            fut = d["future truth (revealed later)"]
            ax.plot(X(fut), Z(fut), color="#1f2733", lw=2.2, ls=(0, (4, 2)), label="truth (revealed later)")
            for meth in ("constant velocity", "Kalman (gravity, no drag)", "fitted physics (drag+gravity)",
                         "GRU", "transformer"):
                if meth in d:
                    c, ls, mk = METHODS[meth]
                    ax.plot(X(d[meth]), Z(d[meth]), color=c, ls=ls, marker=mk, ms=3.5, markevery=5, lw=1.5,
                            label=meth)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("height z (m)")
            ax.grid(alpha=0.25)
            title = "height over time" if xi is None else "side view (x vs height)"
            extra = " — gap right before t0" if row == 1 else ""
            ax.set_title(f"example window {row + 1}{extra}: {title}", fontsize=10.5)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="center left", bbox_to_anchor=(0.81, 0.5), fontsize=9, frameon=False)
    style.frame(fig, "What did each method guess would happen after 'now'?",
                "Dots = what the sensor saw (0.4 s). Dashed black = the true future, revealed only after "
                "forecasting. Red × = frames the sensor missed.", "synthetic",
                SYN + ". No bounces or racket contacts occur inside these windows.")
    cap = """**Question:** given 0.4 s of noisy, gappy observations, where does each method think the ball goes next?

**How to read:** left panels show height against time, with the shaded area being the 0.5 s future that no model was allowed to see; right panels show the same flight from the side. Dots are observations, red × marks missed detections, the dashed black line is the true path (revealed only for scoring), coloured lines are forecasts.

**What it does / does not prove:** two hand-picked windows illustrate behaviour (e.g. constant velocity ignores gravity and drifts upward); they are examples, not averages — see the baseline-comparison figure for statistics. Data: `data/example_windows.csv`."""
    return style.save(fig, out / "m1_fig01_timeline", cap)


# ---------------------------------------------------------------- figure 2: court + 3D


def fig02_court_3d(run: Path, out: Path) -> list[Path]:
    rows = _read(run / "data" / "trajectories_sample.csv")
    traj = defaultdict(list)
    for r in rows:
        traj[(r["set"], r["traj_id"])].append([float(r["x"]), float(r["y"]), float(r["z"])])
    style.apply()
    fig = plt.figure(figsize=(15, 6.6))
    ax = fig.add_axes([0.04, 0.12, 0.47, 0.70])
    _court_lines_xy(ax)
    for (s, _), p in traj.items():
        p = np.array(p)
        ax.plot(p[:, 0], p[:, 1], color="#0B3C8C" if s == "train" else "#D55E00", lw=0.9,
                alpha=0.7, ls="-" if s == "train" else "--")
        ax.plot(p[-1, 0], p[-1, 1], "o" if s == "train" else "s", color="#0B3C8C" if s == "train" else "#D55E00",
                ms=3)
    ax.set_aspect("equal")
    ax.set_xlim(-13.5, 24)
    ax.set_xlabel("x along the court (m)")
    ax.set_ylabel("y across the court (m)")
    ax.set_title("top-down court view (markers = where the ball's centre reaches z = radius)", fontsize=10)
    ax.plot([], [], color="#0B3C8C", label="training-regime drives (30 shown)")
    ax.plot([], [], color="#D55E00", ls="--", label="'lob' regime, test only (10 shown)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax3 = fig.add_axes([0.53, 0.06, 0.45, 0.80], projection="3d")
    for (s, _), p in traj.items():
        p = np.array(p)
        ax3.plot(p[:, 0], p[:, 1], p[:, 2], color="#0B3C8C" if s == "train" else "#D55E00", lw=0.9, alpha=0.7,
                 ls="-" if s == "train" else "--")
    yy = np.array([-5.485, 5.485])
    ax3.plot([0, 0], yy, [0.914, 0.914], color="#1f2733", lw=2)
    for x in (-11.885, 11.885):
        ax3.plot([x, x], yy, [0, 0], color="#5b6472", lw=0.8)
    for y in yy:
        ax3.plot([-11.885, 11.885], [y, y], [0, 0], color="#5b6472", lw=0.8)
    ax3.set_xlabel("x (m)")
    ax3.set_ylabel("y (m)")
    ax3.set_zlabel("height z (m)")
    ax3.view_init(elev=18, azim=-60)
    ax3.set_title("3D view (simulated truth, net drawn at 0.914 m)", fontsize=10)
    style.frame(fig, "What kinds of flights did we simulate?",
                "Blue: the groundstroke-like drives used for training/validation/testing. Orange dashed: "
                "steep, slow lobs used ONLY as a changed-regime test.", "synthetic", SYN)
    cap = """**Question:** what does the simulated data look like on a real court?

**How to read:** left is the court from above (lines in metres, net at x = 0); right is the same flights in 3D. Each line is one simulated flight from launch until the ball's centre reaches the ground (z = ball radius). Blue = training regime, orange dashed = lobs never seen in training.

**What it does not prove:** these are simulated flights with exact physics (no spin, wind, bounce or player choices); they show the data's variety, not real tennis statistics. Many flat drives land long (out): without topspin nothing pulls them down early. The net is drawn for orientation only — net collisions are NOT simulated in this version. Data: `data/trajectories_sample.csv`."""
    return style.save(fig, out / "m1_fig02_court_3d", cap)


# ---------------------------------------------------------------- figure 3: training curves


def fig03_training(run: Path, out: Path) -> list[Path]:
    info = json.loads((run / "training_summary.json").read_text())
    style.apply()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.14, wspace=0.08)
    for ax, mname in zip(axes, ("GRU", "transformer"), strict=True):
        c = METHODS[mname][0]
        for k, it in enumerate(i for i in info if i["name"].startswith(mname)):
            st = _read(run / "logs" / f"{it['name']}_steps.csv")
            ep = _read(run / "logs" / f"{it['name']}_epochs.csv")
            n_per = max(1, sum(1 for r in st if r["epoch"] == "0"))
            x = np.array([int(r["step"]) for r in st]) / n_per
            y = np.array([float(r["train_loss"]) for r in st])
            ax.plot(x, y, color=c, alpha=0.12, lw=0.6)
            ax.plot(x, _ema(y), color=c, lw=1.4, ls=["-", "--", ":"][k % 3],
                    label=f"training loss, seed {it['seed']} (smoothed)")
            ex = np.array([int(r["epoch"]) + 1 for r in ep])
            ev = np.array([float(r["val_loss"]) for r in ep])
            ax.plot(ex, ev, color="#1f2733", marker="o", ms=3.5, lw=1, ls=["-", "--", ":"][k % 3],
                    label=f"validation loss, seed {it['seed']}")
            ax.plot(it["best_epoch"] + 1, it["best_val_loss"], marker="*", ms=13, color="#D55E00",
                    zorder=5, label="kept checkpoint (lowest validation)" if k == 0 else None)
        ax.set_yscale("log")
        ax.set_xlabel("epoch (passes over the training windows)")
        ax.set_title(f"{mname}", fontsize=11)
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=7.5, loc="upper right")
    axes[0].set_ylabel("loss = mean squared mistake (normalised units, log scale)")
    style.frame(fig, "Did the networks learn, and when did they stop improving?",
                "Faint = loss on each training batch; solid = smoothed. Black dots = loss on validation flights "
                "the network never trains on. Star = the checkpoint we keep.", "synthetic",
                SYN + ". Data loss only — Phase 1 models have no physics loss term.")
    cap = """**Question:** did training reduce the mistake score, and did it also improve on flights the model never trained on?

**How to read:** the loss is a "mistake score": the average squared difference between predicted and observed future positions, in normalised units (dimensionless, smaller is better, log scale). Coloured lines come from training batches; black dots from the validation split after each epoch. The star marks the epoch kept — chosen by validation loss, never by test data. Training stops early if validation does not improve for 8 epochs.

**What it does not prove:** a low loss on synthetic data says nothing yet about real broadcast video; the loss also compares to NOISY observed futures, so it cannot reach zero. Phase 1 has only a data loss — physics and total losses appear in Phase 3. Data: `logs/*_steps.csv`, `logs/*_epochs.csv`."""
    return style.save(fig, out / "m1_fig03_training_curves", cap)


# ---------------------------------------------------------------- figure 4: loss surface


def fig04_loss_surface(run: Path, out: Path) -> list[Path]:
    tdir = run / "teaching"
    surf = _read(tdir / "loss_surface.csv")
    path = _read(tdir / "optimizer_path.csv")
    summ = json.loads((tdir / "summary.json").read_text())
    cfg = summ["config"]
    prefixes = sorted({r["prefix_s"] for r in surf}, key=float)
    style.apply()
    fig = plt.figure(figsize=(15, 11.2))
    allL = np.array([float(r["loss_m2"]) for r in surf])
    lnorm = mcolors.LogNorm(vmin=max(allL.min(), 1e-4), vmax=allL.max())
    for col, pre in enumerate(prefixes):
        rs = [r for r in surf if r["prefix_s"] == pre]
        s = np.array(sorted({float(r["speed_m_s"]) for r in rs}))
        c = np.array(sorted({float(r["cd"]) for r in rs}))
        L = np.zeros((len(c), len(s)))
        si = {v: i for i, v in enumerate(s)}
        ci = {v: i for i, v in enumerate(c)}
        for r in rs:
            L[ci[float(r["cd"])], si[float(r["speed_m_s"])]] = float(r["loss_m2"])
        S, C = np.meshgrid(s, c)
        pth = [r for r in path if r["prefix_s"] == pre]
        ps = np.array([float(r["speed_m_s"]) for r in pth])
        pc = np.array([float(r["cd"]) for r in pth])
        pl = np.array([float(r["loss_m2"]) for r in pth])
        info = summ["prefixes"][f"{float(pre):.2f}"]
        # 3D surface
        ax = fig.add_axes([0.02 + col * 0.45, 0.50, 0.42, 0.36], projection="3d")
        ax.plot_surface(S, C, np.log10(L), facecolors=plt.cm.coolwarm(lnorm(L)), rstride=2, cstride=2,
                        linewidth=0, antialiased=True, shade=False)
        ax.plot(ps, pc, np.log10(pl) + 0.02, color="black", lw=2)
        ax.scatter([ps[0]], [pc[0]], [np.log10(pl[0])], marker="s", color="black", s=30)
        ax.scatter([ps[-1]], [pc[-1]], [np.log10(pl[-1])], marker="*", color="black", s=90)
        ax.set_xlabel("launch speed (m/s)")
        ax.set_ylabel("drag coefficient Cd")
        ax.set_zlabel("log10 loss (m²)")
        ax.view_init(elev=28, azim=-125)
        ax.set_title(f"observed piece = {float(pre):.2f} s ({info['observed_points']} noisy points)", fontsize=11)
        # contour map
        ax2 = fig.add_axes([0.06 + col * 0.45, 0.08, 0.36, 0.33])
        ax2.contourf(S, C, L, levels=np.geomspace(lnorm.vmin, lnorm.vmax, 30), cmap="coolwarm", norm=lnorm)
        ax2.contour(S, C, L, levels=np.geomspace(lnorm.vmin, lnorm.vmax, 12), colors="white", linewidths=0.4)
        step = 10
        gy, gx = np.gradient(L, c, s)          # ∂L/∂Cd, ∂L/∂s
        # gradient-descent step in the knobs q = (s/10, Cd) moves (Δs, ΔCd) ∝ (−100 ∂L/∂s, −∂L/∂Cd);
        # convert to fractions of each axis so arrows point the right way on screen
        du = (-100 * gx) / (s[-1] - s[0])
        dv = (-gy) / (c[-1] - c[0])
        mag = np.hypot(du, dv) + 1e-30
        ax2.quiver(S[::step, ::step], C[::step, ::step], (du / mag)[::step, ::step], (dv / mag)[::step, ::step],
                   angles="uv", scale_units="width", scale=22, width=0.004, color="#1f2733", alpha=0.6)
        ax2.plot(ps, pc, color="black", lw=2, label="gradient-descent path")
        ax2.plot(ps[0], pc[0], "ks", ms=7, label="start (deliberately bad)")
        ax2.plot(ps[-1], pc[-1], "k*", ms=14, label=f"fit: s={ps[-1]:.2f} m/s, Cd={pc[-1]:.3f}")
        ax2.plot(cfg["true_speed"], cfg["true_cd"], marker="o", mfc="none", mec="#009E73", mew=2.2, ms=12,
                 ls="none", label=f"hidden truth: s={cfg['true_speed']}, Cd={cfg['true_cd']}")
        ax2.set_xlabel("launch speed s (m/s)")
        ax2.set_ylabel("drag coefficient Cd")
        ax2.legend(fontsize=8, loc="upper left")
        ax2.set_title(f"top-down map; arrows = downhill direction. Forecast error next "
                      f"{cfg['future_s']:.1f} s: RMSE {100 * info['future_rmse_m']:.1f} cm", fontsize=9.5)
    cax = fig.add_axes([0.915, 0.10, 0.012, 0.74])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=lnorm, cmap="coolwarm"), cax=cax)
    cb.set_label("training loss (m², log colour scale)\nblue = smaller · warm = larger")
    style.frame(fig, "Why does watching longer pin down the air drag?",
                "Each point of the landscape is one guess of (launch speed, drag coefficient); its height/colour is "
                "the mismatch with the noisy observations. Black = gradient descent's actual path.", "synthetic",
                "Physics-informed regression with two unknowns — NOT a neural network, transformer or PINN. "
                "One simulated flight; blue = lower loss, warm = higher (never negative).")
    s_short = summ["prefixes"][f"{float(prefixes[0]):.2f}"]
    s_long = summ["prefixes"][f"{float(prefixes[-1]):.2f}"]
    cap = f"""**Question:** if we only know where the ball started and its direction, can a short look at its flight tell us both its speed and how much the air slows it?

**How to read:** each figure column is one experiment. Top: the loss landscape in 3D (height = log of the mean squared mismatch in m²). Bottom: the same landscape seen from above, with grey arrows pointing downhill and the black line showing the path gradient descent actually took from the square to the star. The green circle is the hidden truth (s = {cfg['true_speed']} m/s, Cd = {cfg['true_cd']}). Colour: blue = smaller loss, warm = larger loss (all losses are positive).

**What we measured:** with {s_short['observed_points']} points (short piece) the valley is long and flat along the drag direction (curvature ratio ≈ {s_short['condition_number']:.0f}); the fit lands at Cd = {s_short['fitted_cd']:.2f} and the next-{cfg['future_s']:.1f}-s forecast is off by {100 * s_short['future_rmse_m']:.0f} cm RMSE. With {s_long['observed_points']} points the valley tightens (ratio ≈ {s_long['condition_number']:.0f}), Cd = {s_long['fitted_cd']:.3f}, RMSE {100 * s_long['future_rmse_m']:.1f} cm.

**What it does not prove:** this is one simulated flight with only two unknowns and a correct physics model; it is physics-informed regression, not a neural network or PINN. Real video adds unknown depth, spin and camera geometry, which makes identifiability worse, not better. Data: `teaching/*.csv`, `teaching/summary.json`."""
    return style.save(fig, out / "m1_fig04_loss_surface", cap)


# ---------------------------------------------------------------- figure 5: gradients


def _module_label(m: str) -> str:
    """Plain names for transformer modules from either backend.

    PyTorch: encoder.layers.0.linear1 · MLX: blocks.0.linear1 → 'block 1 feed-forward (in)'.
    """
    names = {"cls": "[CLS] summary token", "embed": "frame embedding", "head": "output head",
             "norm": "final layer-norm"}
    if m in names:
        return names[m]
    parts = m.split(".")
    if parts[0] == "encoder" and len(parts) > 3:
        i, rest = int(parts[2]), ".".join(parts[3:])
    elif parts[0] == "blocks" and len(parts) > 2:
        i, rest = int(parts[1]), ".".join(parts[2:])
    else:
        return m
    return f"block {i + 1} " + {
        "linear1": "feed-forward (in)", "linear2": "feed-forward (out)",
        "norm1": "layer-norm before attention", "norm2": "layer-norm before feed-forward",
        "ln1": "layer-norm before attention", "ln2": "layer-norm before feed-forward",
        "self_attn": "attention (query/key/value)", "self_attn.out_proj": "attention output",
        "attention.query_proj": "attention query", "attention.key_proj": "attention key",
        "attention.value_proj": "attention value", "attention.out_proj": "attention output",
    }.get(rest, rest)


def fig05_gradients(run: Path, out: Path) -> list[Path]:
    info = json.loads((run / "training_summary.json").read_text())
    style.apply()
    fig = plt.figure(figsize=(15, 6.4))
    ax = fig.add_axes([0.06, 0.13, 0.36, 0.66])
    for mname in ("GRU", "transformer"):
        it = next(i for i in info if i["name"].startswith(mname))
        st = _read(run / "logs" / f"{it['name']}_steps.csv")
        x = np.array([int(r["step"]) for r in st])
        g = np.array([float(r["grad_norm"]) for r in st])
        c, ls, _ = METHODS[mname]
        ax.plot(x, g, color=c, alpha=0.15, lw=0.5)
        ax.plot(x, _ema(g, 0.02), color=c, ls=ls, lw=1.8, label=f"{mname} seed {it['seed']} (smoothed)")
    ax.axhline(1.0, color="#b40426", ls="--", lw=1, label="clipping threshold (1.0)")
    ax.set_yscale("log")
    ax.set_xlabel("training step (one batch of 64 windows)")
    ax.set_ylabel("total gradient norm (log scale)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8.5)
    ax.set_title("how large are the gradients during training?", fontsize=10.5)

    it = next(i for i in info if i["name"].startswith("transformer"))
    lg = _read(run / "logs" / f"{it['name']}_layer_grads.csv")
    mods = [k for k in lg[0] if k != "step"]
    M = np.array([[float(r[m]) for m in mods] for r in lg]).T           # (modules, steps)
    nb = min(60, M.shape[1])
    edges = np.linspace(0, M.shape[1], nb + 1).astype(int)
    Mb = np.array([[np.log10(np.mean(M[i, a:b]) + 1e-12) for a, b in pairwise(edges)]
                   for i in range(M.shape[0])])
    ax2 = fig.add_axes([0.58, 0.13, 0.33, 0.66])
    im = ax2.imshow(Mb, aspect="auto", cmap="viridis", extent=[0, M.shape[1], len(mods) - 0.5, -0.5])
    ax2.set_yticks(range(len(mods)))
    ax2.set_yticklabels([_module_label(m) for m in mods], fontsize=7.5)
    ax2.set_xlabel("training step")
    ax2.set_title(f"transformer seed {it['seed']}: gradient size per module", fontsize=10.5)
    cb = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.02)
    cb.set_label("log10 gradient norm (bright = larger)")
    style.frame(fig, "Where and how strongly does the mistake score push the weights?",
                "Left: overall gradient size per step. Right: gradient size for each part of the transformer, "
                "averaged over blocks of steps.", "synthetic",
                SYN + ". Gradients describe the model's sensitivity, not ball motion and not attention.")
    cap = """**Question:** how large are the gradients during training, and which parts of the transformer receive them?

**How to read:** a gradient is the direction (and rate) in which the mistake score would grow if a weight changed; training moves weights the opposite way. Left: the total gradient size per step (faint = raw, solid = smoothed, log scale); the red dashed line is the clipping cap — steps above it are scaled down. Right: one row per module of the transformer, one column per block of training steps; brighter = larger gradient (log10, unsigned magnitude, sequential palette).

**What it does not prove:** gradients are about the model's weights, not the ball's physics, and they are not attention weights. Large gradients are not "importance". Data: `logs/*_steps.csv`, `logs/*_layer_grads.csv`."""
    return style.save(fig, out / "m1_fig05_gradients", cap)


# ---------------------------------------------------------------- figure 6: signed errors


def fig06_signed_errors(run: Path, out: Path) -> list[Path]:
    rows = _read(run / "data" / "signed_errors.csv")
    meths = list(dict.fromkeys(r["method"] for r in rows))
    tvals = sorted({float(r["t_s"]) for r in rows})
    nrow = max(int(r["row"]) for r in rows) + 1
    Z = {m: np.zeros((nrow, len(tvals))) for m in meths}
    A = {m: np.zeros((nrow, len(tvals))) for m in meths}
    ti = {v: i for i, v in enumerate(tvals)}
    spd = np.zeros(nrow)
    for r in rows:
        Z[r["method"]][int(r["row"]), ti[float(r["t_s"])]] = float(r["z_error_m"])
        A[r["method"]][int(r["row"]), ti[float(r["t_s"])]] = float(r["abs_error_m"])
        spd[int(r["row"])] = float(r["speed_at_t0_m_s"])
    cv = next(m for m in meths if "constant" in m)
    tm = next(m for m in meths if "transformer" in m)
    ph = next(m for m in meths if "physics" in m)
    lim_cv = float(np.percentile(np.abs(Z[cv]), 99))
    lim_f = float(np.percentile(np.abs(np.concatenate([Z[tm].ravel(), Z[ph].ravel()])), 99))
    ext = [tvals[0] - 0.01, tvals[-1] + 0.01, nrow - 0.5, -0.5]
    style.apply()
    fig = plt.figure(figsize=(18, 7.2))
    y0, h, w = 0.12, 0.62, 0.155
    ax1 = fig.add_axes([0.05, y0, w, h])
    cb1 = fig.add_axes([0.21, y0, 0.007, h])
    ax2 = fig.add_axes([0.295, y0, w, h])
    ax3 = fig.add_axes([0.46, y0, w, h])
    cb2 = fig.add_axes([0.62, y0, 0.007, h])
    ax4 = fig.add_axes([0.715, y0, w, h])
    cb4 = fig.add_axes([0.875, y0, 0.007, h])
    signed = "predicted − true height (m)\nblue = too low · red = too high"
    im = ax1.imshow(Z[cv], aspect="auto", cmap="coolwarm", extent=ext, interpolation="nearest",
                    norm=mcolors.TwoSlopeNorm(vmin=-lim_cv, vcenter=0, vmax=lim_cv))
    fig.colorbar(im, cax=cb1).set_label(signed + f"\nscale ±{lim_cv:.2f} m")
    nf = mcolors.TwoSlopeNorm(vmin=-lim_f, vcenter=0, vmax=lim_f)
    for ax, m in ((ax2, tm), (ax3, ph)):
        im2 = ax.imshow(Z[m], aspect="auto", cmap="coolwarm", norm=nf, extent=ext, interpolation="nearest")
    fig.colorbar(im2, cax=cb2).set_label(signed + f"\nSHARED finer scale ±{100 * lim_f:.0f} cm")
    im4 = ax4.imshow(A[tm], aspect="auto", cmap="viridis", extent=ext, interpolation="nearest")
    fig.colorbar(im4, cax=cb4).set_label("UNSIGNED 3D distance error (m)\nsequential scale")
    for ax, ttl in ((ax1, f"{cv}\nsigned height error (own scale)"), (ax2, f"{tm}\nsigned height error"),
                    (ax3, f"{ph}\nsigned height error"), (ax4, f"{tm}\nunsigned 3D error")):
        ax.set_title(ttl, fontsize=9.5)
        ax.set_xlabel("horizon after t0 (s)")
    yt = np.linspace(0, nrow - 1, 6).astype(int)
    ax1.set_yticks(yt)
    ax1.set_yticklabels([f"{spd[i]:.0f}" for i in yt])
    ax1.set_ylabel(f"{nrow} test flights, sorted by speed at t0 (m/s)")
    for ax in (ax2, ax3, ax4):
        ax.set_yticks(yt)
        ax.set_yticklabels([])
    style.frame(fig, "Which forecasts end up too high or too low, and when?",
                "Each row is one test flight (one window per flight, spread over all speeds), each column a moment "
                "after 'now'. Note the two DIFFERENT signed scales: constant velocity's errors are ~10× larger.",
                "synthetic", SYN)
    cap = f"""**Question:** do the forecasts make systematic mistakes in height, and how do errors grow with the horizon?

**How to read:** rows are {nrow} test flights spread over all ball speeds ({spd.min():.0f}–{spd.max():.0f} m/s at the cutoff, slowest at the top); columns are future times. Colour = predicted height minus true height: blue = forecast too low, red = too high, pale grey ≈ 0. Constant velocity (left) has its OWN scale (±{lim_cv:.2f} m) because it ignores gravity and its forecasts drift far too high; the transformer and fitted physics SHARE a finer scale (±{100 * lim_f:.0f} cm) so they can be compared with each other. The right panel shows the transformer's unsigned 3D distance error on a separate sequential scale.

**Observation (likely explanation, not proven):** several flights are too high or too low for BOTH the transformer and fitted physics by a nearly constant amount; that pattern most likely comes from that flight's noisy observations shifting every method's estimate, which no method can fully undo.

**What it does not prove:** 60 flights from one synthetic test set; patterns describe these models on this simulator only. Data: `data/signed_errors.csv`."""
    return style.save(fig, out / "m1_fig06_signed_errors", cap)


# ---------------------------------------------------------------- figure 8: comparison


def fig08_comparison(run: Path, out: Path) -> list[Path]:
    rows = _read(run / "data" / "error_by_horizon.csv")
    met = json.loads((run / "metrics.json").read_text())
    conds = [("nominal", "same kind of flights,\nsame sensor"),
             ("stress", "same flights, noisier sensor,\n35% missed frames"),
             ("regime", "NEW kind of flight\n(steep slow lobs)")]
    oracle_max = max(float(r["mean_err_m"]) for r in rows if r["method"].startswith("ORACLE"))
    oracle_txt = "below 0.01 mm (CSV precision)" if oracle_max < 1e-5 else f"{oracle_max * 1e3:.2f} mm"
    style.apply()
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.4), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.76, top=0.78, bottom=0.13, wspace=0.07)
    for ax, (c, title) in zip(axes, conds, strict=True):
        for meth, (col, ls, mk) in METHODS.items():
            if meth.startswith("ORACLE"):
                continue
            rs = [r for r in rows if r["condition"] == c and r["method"] == meth]
            seeds = sorted({r["seed"] for r in rs})
            curves = [np.array([float(r["mean_err_m"]) for r in rs if r["seed"] == sd]) for sd in seeds]
            t = np.array([float(r["t_s"]) for r in rs if r["seed"] == seeds[0]])
            if len(seeds) > 1:   # neural nets: mean over seeds, band = range over seeds
                C = np.vstack(curves)
                ax.plot(t, C.mean(0), color=col, ls=ls, marker=mk, markevery=4, ms=4.5, lw=2,
                        label=f"{meth} (mean of {len(seeds)} seeds)")
                ax.fill_between(t, C.min(0), C.max(0), color=col, alpha=0.18, lw=0)
            else:                # baselines: band = 95% interval over test flights
                lo = np.array([float(r["ci_lo"]) for r in rs])
                hi = np.array([float(r["ci_hi"]) for r in rs])
                ax.plot(t, curves[0], color=col, ls=ls, marker=mk, markevery=4, ms=4.5, lw=1.6,
                        label=meth)
                ax.fill_between(t, lo, hi, color=col, alpha=0.15, lw=0)
        for h in (0.2, 0.5):
            ax.axvline(h, color="#5b6472", lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("forecast horizon after t0 (s)")
        ax.grid(alpha=0.25, which="both")
        tr = met["metrics"][c]["transformer"]["ADE@0.5"]
        ph = met["metrics"][c]["fitted physics (drag+gravity)"]["ADE@0.5"]
        ax.text(0.03, 0.97, f"ADE up to 0.5 s:\ntransformer {100 * tr['mean_over_seeds']:.1f} cm\n"
                f"fitted physics {100 * ph['mean_over_seeds']:.1f} cm", transform=ax.transAxes, fontsize=8.5,
                va="top", bbox={"facecolor": "white", "alpha": 0.85, "lw": 0})
    axes[0].set_ylabel("mean distance error (m, log scale)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="center left", bbox_to_anchor=(0.765, 0.5), fontsize=9, frameon=False,
               title="bands: baselines = 95% interval\nnetworks = range over seeds", title_fontsize=8.5)
    style.frame(fig, "Which method forecasts best, and does it survive harder conditions?",
                "Mean 3D distance between forecast and truth at each future moment over all test windows. "
                "Dotted verticals mark the 0.2 s and 0.5 s report horizons.", "synthetic",
                SYN + f". ORACLE check (true state + true physics): max mean error {oracle_txt} — not plotted.")
    cap = f"""**Question:** across many test flights, how far off is each method at each future moment — normally, with a worse sensor, and on a kind of flight it never trained on?

**How to read:** lower is better (log scale, metres). Baselines: line = mean, band = 95% interval from resampling whole test flights. Neural networks: line = mean over 3 training seeds, band = range between the best and worst seed (that spread shows how much a result depends on random initialisation). "Fitted physics" fits a drag+gravity flight to the observed prefix with a drag constant estimated from training data; "Kalman" is a classic tracker with gravity but no drag. The ORACLE (true state + true physics) only checks the scoring code: its largest mean error is {oracle_txt}, so it is not drawn.

**What it does not prove:** the simulator uses exactly the physics that the "fitted physics" baseline assumes, so that baseline has a built-in advantage here; real balls have spin, bounces and players, where the comparison may flip. ADE = average displacement error up to a horizon; FDE = error at that horizon (see `data/metrics.csv`). Data: `data/error_by_horizon.csv`, `data/metrics.csv`."""
    return style.save(fig, out / "m1_fig08_baseline_comparison", cap)


# ---------------------------------------------------------------- figure 10: attention + removal


def fig10_attention_removal(run: Path, out: Path) -> list[Path]:
    att = _read(run / "data" / "attention_cls.csv")
    rem = _read(run / "data" / "input_removal.csv")
    style.apply()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.14, wspace=0.25)
    ax = axes[0]
    for li, ls in zip(sorted({r["layer"] for r in att}), ("-", "--", ":", "-."), strict=False):
        rr = [r for r in att if r["layer"] == li]
        t = np.array([float(r["t_rel_s"]) for r in rr])
        ax.plot(t, [float(r["mean"]) for r in rr], ls=ls, color="#0B3C8C", marker="o", ms=3,
                label=f"layer {int(li) + 1}: mean")
        ax.fill_between(t, [float(r["q25"]) for r in rr], [float(r["q75"]) for r in rr], color="#0B3C8C",
                        alpha=0.12, lw=0)
    ax.set_xlabel("prefix frame time relative to t0 (s)")
    ax.set_ylabel("attention weight from [CLS] (heads averaged)")
    ax.set_title("ATTENTION WEIGHTS: where the summary token looks", fontsize=10.5)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)
    ax2 = axes[1]
    lab = [r["condition"] for r in rem]
    m = np.array([float(r["ADE05_m"]) for r in rem]) * 100
    lo = np.array([float(r["lo"]) for r in rem]) * 100
    hi = np.array([float(r["hi"]) for r in rem]) * 100
    ax2.bar(lab, m, color=["#8c8c8c", "#56B4E9", "#D55E00"], yerr=[m - lo, hi - m], capsize=6,
            hatch=["", "//", "xx"])
    for i, v in enumerate(m):
        ax2.text(i, hi[i] + 0.02 * hi.max(), f"{v:.1f} cm", ha="center", va="bottom", fontsize=9.5)
    ax2.set_ylim(0, hi.max() * 1.15)
    ax2.set_ylabel("transformer ADE up to 0.5 s (cm)")
    ax2.set_title("INPUT-REMOVAL TEST: what happens if frames are hidden?", fontsize=10.5)
    ax2.grid(alpha=0.25, axis="y")
    style.frame(fig, "Which past moments does the transformer use?",
                "Left: attention weights (a description of the computation). Right: an experiment — hide part of the "
                "input and measure how much worse the forecast gets (error bars = 95% interval).", "synthetic",
                SYN + ". Attention weights are not proof of importance; the removal test is the evidence.")
    cap = """**Question:** which parts of the observed 0.4 s does the transformer rely on?

**How to read:** left — for each prefix frame, the average attention weight the [CLS] summary token gives it (band = middle 50% of test windows); missed frames get zero weight by construction. Right — the transformer's average error (ADE up to 0.5 s) when nothing is hidden, when the OLDEST 0.1 s is hidden, and when the NEWEST 0.1 s is hidden.

**What it does / does not prove:** attention weights describe how information is mixed, not how much each frame matters, so they are not a causal explanation. The removal test is a direct experiment: a large error increase when the newest frames are hidden shows the model depends on them, even though attention to those frames is small — a concrete example of why attention is not importance. Two confounds: hiding the newest frames also moves the reference "last seen" position and lengthens the effective forecast; and 5 missing frames in a row never occurred in training (random 10% dropout), so part of both increases is the model meeting an unfamiliar input pattern. Data: `data/attention_cls.csv`, `data/input_removal.csv`."""
    return style.save(fig, out / "m1_fig10_attention_removal", cap)


def make_all(run: Path) -> list[Path]:
    run = Path(run).resolve()
    out = run / "figures"
    made = []
    for f in (fig01_timeline, fig02_court_3d, fig03_training, fig04_loss_surface, fig05_gradients,
              fig06_signed_errors, fig08_comparison, fig10_attention_removal):
        made += f(run, out)
    return made
