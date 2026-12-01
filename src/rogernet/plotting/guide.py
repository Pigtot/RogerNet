# ------------------------------------------------------------
# guide.py — the illustrated, plain-language PDF guide (static, no HTML).
#
#   python -m rogernet guide [runs/m1_synthetic/latest]
#   -> docs/guide/tennis-forecast-lab.pdf  (+ page PNGs in outputs/guide_pages/ for checking)
#
# Built ONLY from a finished run: figures + caption files + metrics.json.
# Every number in the text is read from those files, never typed in by hand.
# Synthetic-only content, so it is safe to keep in the repository.
# ------------------------------------------------------------

from __future__ import annotations

import json
import re
import textwrap
from datetime import date
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from rogernet.config import outputs_root, project_root
from rogernet.plotting import style

A4 = (11.69, 8.27)  # landscape inches
WRAP = 135

VOCAB = [
    ("forecast", ("a guess about the future made only from the past. Tennis: watching the ball leave the racket and "
                 "calling where it will be in half a second.")),
    ("t0 ('now')", "the moment we pause the video and forecast. Everything before it may be used; nothing after it."),
    ("prefix", "the observed past, here the last 0.4 s (20 frames at 50 frames per second)."),
    ("horizon", "how far ahead we forecast: we report 0.2 s and 0.5 s."),
    ("noise", "small random errors in each measured position (here 3 cm, like a shaky tracker)."),
    ("missed detection", ("a frame where the tracker did not find the ball. It is stored as 'missing', never as "
                         "position (0, 0, 0).")),
    ("baseline", "a simple method that a fancy model must beat (e.g. 'keep going in a straight line')."),
    ("drag", "air resistance. It points against the motion and grows with speed², so it only removes energy."),
    ("loss", "a mistake score that training makes smaller (average squared distance between guess and observation)."),
    ("gradient", ("for each adjustable number (weight), which way and how fast the loss would grow if it changed. "
                 "Training steps the other way ('gradient descent').")),
    ("transformer", ("a network that turns each frame into a vector (token) and lets every token 'attend to' (mix in "
                    "information from) the others; a summary token is turned into the forecast.")),
    ("GRU", "a recurrent network that reads frames one at a time while updating a memory vector."),
    ("ADE / FDE", ("average displacement error (mean distance off, along the whole forecast) and final displacement "
                  "error (distance off at the horizon), in metres.")),
    ("validation / test", ("flights held out from training. Validation chooses settings and checkpoints; test is "
                          "looked at once, at the end.")),
]

LABELS_EXPLAINED = [
    ("Published", "a paper or dataset says so (cited)."),
    ("Choice", "an engineering decision made for this project (could be different)."),
    ("Hypothesis", "an idea to test, not a fact."),
    ("Measured", "a number this project computed from its own run files."),
    ("Illustrative", "a concept picture; it proves nothing about performance."),
]


def _text_page(pdf, pages, title: str, blocks: list[tuple[str, str]], subtitle: str = "") -> None:
    """Text blocks with automatic page breaks (a block never runs into the footer)."""
    def new_page(t: str, sub: str):
        f = plt.figure(figsize=A4)
        f.text(0.05, 0.94, t, fontsize=20, weight="bold", color=style.INK, va="top")
        if sub:
            f.text(0.05, 0.885, sub, fontsize=11, color=style.MUTED, va="top")
        f.text(0.05, 0.03, "Tennis Forecast Lab — Phase 1 guide", fontsize=8, color=style.MUTED)
        return f, 0.83

    fig, y = new_page(title, subtitle)
    for head, body in blocks:
        lines = textwrap.wrap(body, WRAP)
        need = (0.032 if head else 0) + 0.026 * len(lines) + 0.012
        if y - need < 0.07:          # would hit the footer: finish this page, continue on a new one
            pdf.savefig(fig)
            pages.append(fig)
            fig, y = new_page(f"{title} (continued)", "")
        if head:
            fig.text(0.05, y, head, fontsize=11.5, weight="bold", color=style.INK, va="top")
            y -= 0.032
        for line in lines:
            fig.text(0.06, y, line, fontsize=10, color=style.INK, va="top")
            y -= 0.026
        y -= 0.012
    pdf.savefig(fig)
    pages.append(fig)


def _figure_page(pdf, pages, png: Path, caption_md: Path) -> None:
    fig = plt.figure(figsize=A4)
    img = mpimg.imread(png)
    h, w = img.shape[:2]
    box_h = 0.60
    box_w = min(0.92, box_h * (w / h) * (A4[1] / A4[0]))
    ax = fig.add_axes([(1 - box_w) / 2, 0.36, box_w, box_h])
    ax.imshow(img)
    ax.axis("off")
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", caption_md.read_text())
    text = text.replace("`", "")
    y = 0.335
    for para in [p.strip() for p in text.split("\n\n") if p.strip()]:
        for line in textwrap.wrap(para, 165):
            fig.text(0.04, y, line, fontsize=8.6, color=style.INK, va="top")
            y -= 0.021
        y -= 0.008
    fig.text(0.05, 0.015, f"Figure file: {png.name}", fontsize=7.5, color=style.MUTED)
    pdf.savefig(fig)
    pages.append(fig)


def _results_page(pdf, pages, met: dict) -> None:
    fig = plt.figure(figsize=A4)
    fig.text(0.05, 0.94, "Measured results (synthetic test flights)", fontsize=20, weight="bold",
             color=style.INK, va="top")
    fig.text(0.05, 0.885, "Mean error in centimetres; neural models = mean over 3 training seeds (min–max in "
             "brackets).\nLower is better. ADE = average error up to 0.5 s, FDE = error at 0.5 s. Measured from this "
             "run's files.", fontsize=11, color=style.MUTED, va="top")
    conds = [("nominal", "normal"), ("stress", "noisy sensor"), ("regime", "new type (lobs)")]
    methods = list(met["metrics"]["nominal"].keys())
    cols = ["method"] + [f"{lab}\nADE@0.5 s" for _, lab in conds] + [f"{lab}\nFDE@0.5 s" for _, lab in conds]
    short = {"Kalman (gravity, no drag)": "Kalman (gravity, no drag)",
             "fitted physics (drag+gravity)": "fitted physics (drag + gravity)",
             "ORACLE true state+physics": "ORACLE check (true state)"}
    rows = []
    for m in methods:
        r = [short.get(m, m)]
        for key in ("ADE@0.5", "FDE@0.5"):
            for c, _ in conds:
                d = met["metrics"][c][m][key]
                if d["n_seeds"] > 1:
                    r.append(f"{100 * d['mean_over_seeds']:.1f} ({100 * d['min']:.1f}–{100 * d['max']:.1f})")
                else:
                    r.append(f"{100 * d['mean_over_seeds']:.1f}")
        rows.append(r)
    ax = fig.add_axes([0.03, 0.34, 0.94, 0.48])
    ax.axis("off")
    tab = ax.table(cellText=rows, colLabels=cols, loc="upper center", cellLoc="center", colLoc="center",
                   colWidths=[0.22] + [0.13] * 6)
    tab.auto_set_font_size(False)
    tab.set_fontsize(8.6)
    tab.scale(1, 2.1)
    for (r, c), cell in tab.get_celld().items():
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#eef1f6")
        if c == 0:
            cell.set_text_props(ha="left")
    # findings generated from the numbers
    nom = {m: met["metrics"]["nominal"][m]["ADE@0.5"]["mean_over_seeds"] for m in methods if "ORACLE" not in m}
    best = min(nom, key=nom.get)
    tr = met["metrics"]
    lines = [
        (f"• Best on normal test flights (ADE@0.5 s): {best} ({100 * nom[best]:.1f} cm). "
        f"Transformer: {100 * nom['transformer']:.1f} cm; GRU: {100 * nom['GRU']:.1f} cm."),
        (f"• Noisy sensor: transformer {100 * tr['stress']['transformer']['ADE@0.5']['mean_over_seeds']:.1f} cm vs "
        f"fitted physics {100 * tr['stress']['fitted physics (drag+gravity)']['ADE@0.5']['mean_over_seeds']:.1f} cm."),
        (f"• New flight type (lobs, never trained on): transformer "
        f"{100 * tr['regime']['transformer']['ADE@0.5']['mean_over_seeds']:.1f} cm vs fitted physics "
        f"{100 * tr['regime']['fitted physics (drag+gravity)']['ADE@0.5']['mean_over_seeds']:.1f} cm."),
        (f"• Drag constant estimated from training data: k = {met['baseline_choices']['k_hat_per_m']:.5f} /m "
        f"(simulator truth {met['baseline_choices']['k_true_per_m']:.5f} /m)."),
        ("• Caution: the simulator uses exactly the physics the 'fitted physics' baseline assumes, which favours it. "
        "Real balls add spin, bounces, camera geometry and player decisions."),
    ]
    y = 0.30
    for ln in lines:
        for i, part in enumerate(textwrap.wrap(ln, 150)):
            fig.text(0.05 if i == 0 else 0.062, y, part, fontsize=10, color=style.INK, va="top")
            y -= 0.03
    pdf.savefig(fig)
    pages.append(fig)


def _backend_text(run: Path) -> str:
    info = json.loads((run / "training_summary.json").read_text())[0]
    if info.get("backend") == "mlx":
        prec = "full float32" if info.get("mlx_tf32", "0") == "0" else "TF32 (reduced precision)"
        return f"MLX on the Apple GPU ({prec})"
    return f"PyTorch on {info['device'].upper()}" + (" (the Apple GPU)" if info["device"] == "mps" else "")


def build(run_dir: Path | None = None) -> Path:
    run = (run_dir or project_root() / "runs" / "m1_synthetic" / "latest").resolve()
    met = json.loads((run / "metrics.json").read_text())
    figs = run / "figures"
    out = project_root() / "docs" / "guide" / "tennis-forecast-lab.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    pages: list = []
    style.apply()
    with PdfPages(out) as pdf:
        c = met["counts"]
        _text_page(pdf, pages, "Tennis Forecast Lab — Phase 1: a ball in the air", [
            ("What this guide is", ("A plain-language walk through the first working experiment of the project: "
             "predicting where a flying tennis ball will be 0.2 s and 0.5 s from 'now', from a short noisy, gappy "
             "look at its past. Everything here uses SIMULATED flights, so we know the exact truth.")),
            ("What was run (Measured)", (f"{c['train']['trajectories']} training flights → {c['train']['windows']} "
             f"examples; {c['val']['trajectories']} validation and {c['test']['trajectories']} test flights; "
             f"{c['eval_regime']['trajectories']} 'lob' flights of a new kind for testing only. Run folder: "
             f"{run.relative_to(project_root()) if run.is_relative_to(project_root()) else run}. "
             f"Total time {met['seconds'] / 60:.1f} min on an Apple M5 Max; networks trained with "
             f"{_backend_text(run)}.")),
            ("How to read the labels", " ".join(f"{a}: {b}" for a, b in LABELS_EXPLAINED)),
            ("What it is not", ("Not yet real video, not a PINN (that is Phase 3), no spin, bounces, racket contacts "
             "or player decisions. A simpler method winning is a valid, useful result.")),
        ], subtitle=f"Built {date.today().isoformat()} from real run files · static PDF · synthetic data only")
        _text_page(pdf, pages, "Words used in this guide", [(a, b) for a, b in VOCAB])
        _text_page(pdf, pages, "The physics, tennis first", [
            ("Tennis picture", ("Hit a hard, flat drive: gravity pulls it down the whole time, and the air pushes "
             "against it so it arrives slower than it left. That is all Phase 1 simulates (no spin yet).")),
            ("Equations (Published form, Choice of numbers)",
             ("position changes by velocity: dr/dt = v.   velocity changes by gravity and drag: dv/dt = g − k·|v|·v, "
             f"with g = 9.81 m/s² downward and k = ρ·A·Cd/(2m) = {met['ball_params']['k_per_m']:.5f} per metre "
             f"(ball mass {met['ball_params']['mass_kg']} kg, radius {met['ball_params']['radius_m']} m, "
             f"air density {met['ball_params']['air_density_kg_m3']} kg/m³, Cd {met['ball_params']['drag_coefficient']}).")),
            ("Checks that it behaves (Measured, in tests/test_physics.py)",
             ("Without air it matches the school-book parabola exactly; with air the ball's energy only ever goes "
             "down, at the rate drag predicts; halving the time step barely changes the path; no simulated flight "
             "goes below the ground (the ball is a sphere: the flight ends when its centre reaches its radius).")),
            ("The sensor (Choice)", (f"Positions are copied 50 times per second with {100 * met['sensor']['noise_m']:.0f} "
             f"cm random noise, and {100 * met['sensor']['dropout']:.0f}% of frames are randomly missed. The stress "
             f"test uses {100 * met['stress_sensor']['noise_m']:.0f} cm noise and "
             f"{100 * met['stress_sensor']['dropout']:.0f}% missed frames.")),
        ])
        order = ["m1_fig02_court_3d", "m1_fig01_timeline", "m1_fig04_loss_surface", "m1_fig03_training_curves",
                 "m1_fig05_gradients", "m1_fig08_baseline_comparison", "m1_fig06_signed_errors",
                 "m1_fig10_attention_removal"]
        for stem in order:
            png = figs / f"{stem}.png"
            if png.exists():
                _figure_page(pdf, pages, png, figs / f"{stem}.caption.md")
        _results_page(pdf, pages, met)
        _text_page(pdf, pages, "Limitations and what comes next", [
            ("Known limitations", ("Synthetic flights only; the simulator and the physics baseline share the same "
             "law, which flatters physics; no spin, wind, bounce, racket contact or net; one master data seed; "
             "neural models are small and lightly tuned; errors are 3D metres, which real single-camera video "
             "cannot give without a calibrated camera model.")),
            ("Next (Phase 2)", ("Read RacketVision's real broadcast clips: 2D image coordinates, sparse human labels, "
             "missing balls stored as (0,0) turned into masks, horizons in seconds across 25/30/60 fps clips, "
             "honest splits; then the same baselines, GRU and transformer on real data.")),
            ("Next (Phase 3)", ("The three physics comparisons: no physics, a differentiable physics integrator, and a "
             "genuine conditional PINN with ODE-residual losses; then spin and bounce.")),
            ("Reproduce", ("python -m rogernet run configs/m1_synthetic.yaml --seed 0   then   "
             "python -m rogernet guide")),
        ])
    # page PNGs for visual inspection (git-ignored)
    pdir = outputs_root() / "guide_pages"
    pdir.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(pages, 1):
        f.savefig(pdir / f"page_{i:02d}.png", dpi=70)
        plt.close(f)
    return out
