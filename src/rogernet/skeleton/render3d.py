# ------------------------------------------------------------
# render3d.py — static scientific 3D figures of a SAVED skeletal motion (motion.json + .npz).
#
# Rule: the renderer only draws numbers that are in the files. It never smooths, repairs,
# extends or re-times a trajectory. Same files + same config → same figures.
#
# Visual language (never colour alone; every figure has a legend + label footer):
#   Player A  blue  #0072B2   ·  Player B  orange #E69F00   ·  ball  lime fill, black edge
#   joints = dots, bones = lines, racket = handle line + head rim (+ string-normal tick in close-ups)
#   ball path: SOLID = simulated/observed, DASHED = predicted (only if the file has a cutoff_s)
#   contact = star in the hitter's colour, court bounce = black "x"
#   ghosted poses: older = fainter
# Cameras (all metric, true scale: no axis is stretched):
#   1 broadcast  perspective from high behind Player A's baseline
#   2 overhead   top-down (x, y) tactical view
#   3 side       (x, z) view from the side fence, shows ball height
#   4 mocap      oblique perspective close-up around one player
# ------------------------------------------------------------

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from rogernet.plotting import style  # noqa: E402
from rogernet.rally import court  # noqa: E402
from rogernet.skeleton.body import BONES, J  # noqa: E402
from rogernet.skeleton.racket import RacketModel, racket_points  # noqa: E402

COL = {"A": "#0072B2", "B": "#E69F00", "ball": "#B5D900", "ball_edge": "#1f1f1f", "ball_path": "#6F8A00",
       "court": "#7fa37a", "net": "#444444"}
DARK = {"A": "#003F63", "B": "#8A5F00"}


@dataclass
class RenderConfig:
    dpi: int = 220
    ghost_s: float = 0.5          # ghost poses this far back
    ghost_step_s: float = 0.1
    trail_s: float = 1.2          # ball / root trail length in the camera views
    broadcast: tuple = (17.0, 180.0, 0.38)   # elev, azim, focal length (perspective)
    mocap: tuple = (14.0, -62.0, 0.6)
    mocap_half_m: float = 1.7     # close-up box half-width around the player

    def as_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- loading helpers


class Scene:
    """Read-only access to a loaded motion."""

    def __init__(self, meta: dict, A: dict):
        self.meta, self.A = meta, A
        self.t = A["t"]
        self.rm = RacketModel(**meta["racket_model"])
        self.cut = meta.get("cutoff_s")

    def i(self, time_s: float) -> int:
        return int(np.argmin(np.abs(self.t - time_s)))

    def joints(self, k, i):
        return self.A[f"{k}_joints"][i]

    def racket(self, k, i):
        return racket_points(self.A[f"{k}_racket_butt"][i], self.A[f"{k}_racket_R"][i], self.rm)

    def events(self, types=("contact", "bounce")):
        return [e for e in self.meta["events"] if e["type"] in types]

    def label(self) -> str:
        return self.meta["label"]

    def footer(self) -> str:
        pv = self.meta["provenance"]
        return (f"ball: {pv['ball']} · player roots: {pv['player_root']} · joints: {pv['joints']} · "
                f"racket orientation: {pv['racket_orientation']} · units: metres, seconds")


# ---------------------------------------------------------------- primitives (3D and 2D)


def _proj(P: np.ndarray, plane: str | None) -> tuple:
    """3D points → coordinate tuple for a 3D axis (plane None) or a 2D projection ('xy'/'xz')."""
    P = np.atleast_2d(P)
    if plane is None:
        return P[:, 0], P[:, 1], P[:, 2]
    a, b = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}[plane]
    return P[:, a], P[:, b]


def draw_court(ax, plane: str | None, *, lw=0.9) -> None:
    if plane == "xz":
        ax.plot([-court.BASELINE_X, court.BASELINE_X], [0, 0], color=COL["court"], lw=2.0)
        ax.plot([0, 0], [0, court.NET_CENTRE_H], color=COL["net"], lw=2.4)
        ax.plot([0, 0], [court.NET_CENTRE_H, court.NET_POST_H], color=COL["net"], lw=1.0, ls=":")
        for x in (-court.SERVICE_X, court.SERVICE_X, -court.BASELINE_X, court.BASELINE_X):
            ax.plot([x, x], [0, 0.06], color=COL["court"], lw=1.2)
        return
    for (x0, y0), (x1, y1) in court.court_segments():
        if plane is None:
            ax.plot([x0, x1], [y0, y1], [0, 0], color=COL["court"], lw=lw)
        else:
            ax.plot([x0, x1], [y0, y1], color=COL["court"], lw=lw * 1.3)
    if plane is None:
        yy = np.linspace(-court.NET_POST_Y, court.NET_POST_Y, 2)
        Y, Z = np.meshgrid(yy, np.array([0.0, 1.0]))
        ax.plot_surface(np.zeros_like(Y), Y, Z * court.net_height(Y), color="#555555", alpha=0.18, lw=0)
        y = np.linspace(-court.NET_POST_Y, court.NET_POST_Y, 9)
        ax.plot(np.zeros_like(y), y, court.net_height(y), color=COL["net"], lw=1.1)
        for yp in (-court.NET_POST_Y, court.NET_POST_Y):
            ax.plot([0, 0], [yp, yp], [0, court.NET_POST_H], color=COL["net"], lw=1.2)
    else:
        ax.plot([0, 0], [-court.NET_POST_Y, court.NET_POST_Y], color=COL["net"], lw=2.2)


def draw_skeleton(ax, P: np.ndarray, color: str, plane: str | None = None, *, alpha=1.0, lw=1.8, ms=9,
                  dots=True) -> None:
    for p, c in BONES:
        ax.plot(*_proj(P[[p, c]], plane), color=color, lw=lw, alpha=alpha, solid_capstyle="round")
    if dots:
        kw = {"depthshade": False} if plane is None else {}
        ax.scatter(*_proj(P, plane), s=ms, color=color, edgecolor="white", linewidth=0.3, alpha=alpha,
                   zorder=4, **kw)
        ax.scatter(*_proj(P[J["head"]], plane), s=ms * 3.2, color=color, edgecolor="white", linewidth=0.5,
                   alpha=alpha, zorder=4, **kw)


def draw_racket(ax, rk: dict, color: str, plane: str | None = None, *, alpha=1.0, lw=1.6, normal=False) -> None:
    ax.plot(*_proj(rk["handle"], plane), color=color, lw=lw * 1.6, alpha=alpha, solid_capstyle="round")
    ax.plot(*_proj(rk["rim"], plane), color=color, lw=lw, alpha=alpha)
    if normal:
        ax.plot(*_proj(np.stack([rk["centre"], rk["normal_tip"]]), plane), color=color, lw=0.9, alpha=alpha, ls=":")


def draw_ball(ax, b: np.ndarray, plane: str | None = None, s=34) -> None:
    kw = {"depthshade": False} if plane is None else {}
    ax.scatter(*_proj(b, plane), s=s, color=COL["ball"], edgecolor=COL["ball_edge"], linewidth=0.8, zorder=6, **kw)


def draw_path(ax, P: np.ndarray, t: np.ndarray, cut, plane, color, lw=1.3, alpha=1.0) -> None:
    """Solid before the cutoff (or everywhere if there is none), dashed after it."""
    if cut is None:
        ax.plot(*_proj(P, plane), color=color, lw=lw, alpha=alpha)
        return
    m = t <= cut
    ax.plot(*_proj(P[m], plane), color=color, lw=lw, alpha=alpha)
    ax.plot(*_proj(P[~m], plane), color=color, lw=lw, alpha=alpha, ls="--")


def draw_events(ax, sc: Scene, t_lo: float, t_hi: float, plane: str | None, s=110) -> None:
    kw = {"depthshade": False} if plane is None else {}
    for e in sc.events():
        if not (t_lo - 1e-6 <= e["t"] <= t_hi + 1e-6):
            continue
        p = np.asarray(e["pos"])
        if e["type"] == "contact":
            ax.scatter(*_proj(p, plane), marker="*", s=s, color=COL[e["player"]], edgecolor="black",
                       linewidth=0.5, zorder=7, **kw)
        else:
            ax.scatter(*_proj(p, plane), marker="x", s=s * 0.35, color="black", linewidth=1.3, zorder=7, **kw)


def _setup3d(ax, xlim, ylim, zlim, elev, azim, focal, fs=7):
    ax.set_proj_type("persp", focal_length=focal)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(*zlim)
    ax.set_box_aspect((xlim[1] - xlim[0], ylim[1] - ylim[0], zlim[1] - zlim[0]))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("x along court (m)", fontsize=fs, labelpad=1)
    ax.set_ylabel("y across (m)", fontsize=fs, labelpad=1)
    ax.set_zlabel("height z (m)", fontsize=fs, labelpad=1)
    ax.tick_params(labelsize=fs - 1, pad=0)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((0.97, 0.98, 0.97, 1.0))


def scene_at(ax, sc: Scene, i: int, view: str, rc: RenderConfig, *, focus: str = "A", ghosts=True,
             title: str | None = None) -> None:
    """Draw everything at frame i from one camera."""
    t = sc.t
    plane = {"overhead": "xy", "side": "xz"}.get(view)
    t_now = t[i]
    lo = max(0, sc.i(t_now - rc.trail_s))
    if view == "mocap":
        c = sc.A[f"{focus}_root"][i]
        h = rc.mocap_half_m
        xl, yl, zl = (c[0] - h, c[0] + h), (c[1] - h, c[1] + h), (0.0, 2.6)
    else:
        xl, yl, zl = (-14.0, 14.0), (-7.5, 7.5), (0.0, 4.0)
    if plane is None:
        el, az, fo = rc.broadcast if view == "broadcast" else rc.mocap
        _setup3d(ax, xl, yl, zl, el, az, fo)
    draw_court(ax, plane)
    # ball trail + now
    draw_path(ax, sc.A["ball"][lo:i + 1], t[lo:i + 1], sc.cut, plane, COL["ball_path"], lw=1.4)
    draw_events(ax, sc, t[lo], t_now, plane, s=70 if view != "mocap" else 140)
    draw_ball(ax, sc.A["ball"][i], plane, s=26 if view != "mocap" else 60)
    for k in ("A", "B"):
        if view == "mocap" and k != focus:
            continue
        root = sc.A[f"{k}_root"]
        draw_path(ax, np.c_[root[lo:i + 1, :2], np.zeros(i + 1 - lo)], t[lo:i + 1], sc.cut, plane, COL[k],
                  lw=1.0, alpha=0.6)
        if ghosts:
            for g in np.arange(rc.ghost_s, 0, -rc.ghost_step_s):
                j = sc.i(t_now - g)
                if j == i or j < 0:
                    continue
                a = 0.12 + 0.35 * (1 - g / rc.ghost_s)
                draw_skeleton(ax, sc.joints(k, j), COL[k], plane, alpha=a, lw=1.0, dots=False)
                draw_racket(ax, sc.racket(k, j), COL[k], plane, alpha=a, lw=0.8)
        lw = 2.2 if view == "mocap" else 1.5
        draw_skeleton(ax, sc.joints(k, i), COL[k], plane, lw=lw, ms=14 if view == "mocap" else 5)
        draw_racket(ax, sc.racket(k, i), DARK[k], plane, lw=lw * 0.8, normal=view == "mocap")
    if plane is not None:
        ax.set_aspect("equal")
        if plane == "xy":
            ax.set_xlim(-14, 14)
            ax.set_ylim(-7.5, 7.5)
            ax.set_xlabel("x along court (m)")
            ax.set_ylabel("y across (m)")
        else:
            ax.set_xlim(-14, 14)
            ax.set_ylim(-0.1, 3.6)
            ax.set_xlabel("x along court (m)")
            ax.set_ylabel("height z (m)")
        ax.grid(alpha=0.25)
    ax.set_title(title or f"{view} view · t = {t_now:.2f} s", fontsize=9.5)


def legend_handles(mocap=False) -> list:
    h = [Line2D([], [], color=COL["A"], lw=2, marker="o", ms=4, label="Player A (joints + bones)"),
         Line2D([], [], color=COL["B"], lw=2, marker="o", ms=4, label="Player B (joints + bones)"),
         Line2D([], [], color="#555555", lw=1.6, label="racket: handle + head rim (dark shade)"),
         Line2D([], [], color=COL["ball_path"], lw=1.4, marker="o", mfc=COL["ball"], mec="black",
                label="ball now + path (solid = simulated)"),
         Line2D([], [], marker="*", ls="", color="#777777", mec="black", ms=10, label="racket contact (hitter colour)"),
         Line2D([], [], marker="x", ls="", color="black", label="court bounce"),
         Line2D([], [], color="#888888", lw=1, alpha=0.35, label="faint figures = ghost poses (earlier)")]
    if mocap:
        h.append(Line2D([], [], color="#555555", lw=0.9, ls=":", label="dotted tick = string-bed normal"))
    return h


# ---------------------------------------------------------------- figures


def _save(fig, out: Path, caption: str, rc: RenderConfig) -> list[Path]:
    with plt.rc_context({"savefig.dpi": rc.dpi}):
        return style.save(fig, out, caption)


def camera_views(sc: Scene, i: int, rc: RenderConfig, out_dir: Path, focus: str) -> list[Path]:
    """Four separate camera figures + one 2×2 overview of the same moment."""
    paths = []
    specs = {"broadcast": ((11, 6.6), "1 · Broadcast-style view: where is everyone at this moment?",
                           "Perspective from high behind Player A's baseline (camera like TV). True scale: no axis stretched."),
             "overhead": ((11, 6.6), "2 · Overhead tactical view: who is where on the court?",
                          "Top-down: x runs along the court (net at x = 0), y across it. Faint lines = paths over the last "
                          f"{rc.trail_s:.1f} s."),
             "side": ((13, 4.4), "3 · Side view: how high does the ball fly?",
                      "Seen from the side fence: x along the court, z = height. Same scale on both axes, so the arc "
                      "looks flatter than in a stretched plot."),
             "mocap": ((8.5, 8.0), f"4 · Motion-capture view: what is Player {focus}'s body doing?",
                       f"Oblique close-up around Player {focus}. Faint figures = the same body {rc.ghost_s:.1f} s "
                       "earlier in 0.1 s steps.")}
    for view, (size, title, sub) in specs.items():
        fig = plt.figure(figsize=size)
        ax = fig.add_subplot(111, projection="3d" if view in ("broadcast", "mocap") else None)
        scene_at(ax, sc, i, view, rc, focus=focus)
        fig.legend(handles=legend_handles(view == "mocap"), loc="lower center", ncol=4 if view != "mocap" else 2,
                   fontsize=7.2, frameon=False, bbox_to_anchor=(0.5, 0.035))
        fig.subplots_adjust(left=0.06, right=0.97, top=0.84, bottom=0.2 if view != "side" else 0.33)
        if view in ("broadcast", "mocap"):
            fig.subplots_adjust(left=0.0, right=1.0)
        style.frame(fig, title, sub, sc.label(), sc.footer())
        paths += _save(fig, out_dir / f"view_{i:04d}_{view}", _caption_view(view, sc, i), rc)
    fig = plt.figure(figsize=(15, 11))
    for n, view in enumerate(("broadcast", "overhead", "side", "mocap")):
        ax = fig.add_subplot(2, 2, n + 1, projection="3d" if view in ("broadcast", "mocap") else None)
        scene_at(ax, sc, i, view, rc, focus=focus)
    fig.legend(handles=legend_handles(True), loc="lower center", ncol=4, fontsize=7.8, frameon=False,
               bbox_to_anchor=(0.5, 0.025))
    fig.subplots_adjust(left=0.04, right=0.98, top=0.90, bottom=0.1, hspace=0.18, wspace=0.08)
    style.frame(fig, f"One moment, four cameras (t = {sc.t[i]:.2f} s)",
                "Same saved numbers, four viewpoints: broadcast, overhead, side (height), motion-capture close-up.",
                sc.label(), sc.footer())
    paths += _save(fig, out_dir / f"views_{i:04d}_overview", _caption_view("overview", sc, i), rc)
    return paths


def storyboard(sc: Scene, times: np.ndarray, rc: RenderConfig, out: Path, *, view="broadcast", focus="A",
               title: str, subtitle: str, caption: str) -> list[Path]:
    n = len(times)
    cols = 4 if n > 4 else n
    rows = int(np.ceil(n / cols))
    fig = plt.figure(figsize=(4.4 * cols, 3.9 * rows + 1.6))
    for p, tt in enumerate(times):
        i = sc.i(tt)
        ax = fig.add_subplot(rows, cols, p + 1, projection="3d" if view in ("broadcast", "mocap") else None)
        ev = [e for e in sc.events() if abs(e["t"] - sc.t[i]) < 0.5 / sc.meta["fps"] + 1e-9]
        tag = (" · " + ", ".join(f"{e['type']}" + (f" {e['player']}" if "player" in e else "") for e in ev)) if ev else ""
        scene_at(ax, sc, i, view, rc, focus=focus, title=f"t = {sc.t[i]:.2f} s{tag}")
        ax.tick_params(labelsize=5)
    fig.legend(handles=legend_handles(view == "mocap"), loc="lower center", ncol=4, fontsize=7.8, frameon=False,
               bbox_to_anchor=(0.5, 0.012))
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 1.05 / fig.get_size_inches()[1],
                        bottom=0.75 / fig.get_size_inches()[1], hspace=0.12, wspace=0.02)
    style.frame(fig, title, subtitle, sc.label(), sc.footer())
    return _save(fig, out, caption, rc)


def swing_paths(sc: Scene, strokes: list[dict], rc: RenderConfig, out: Path) -> list[Path]:
    """3D wrist + racket-head paths around contact, coloured by time relative to contact."""
    fig = plt.figure(figsize=(7.2 * len(strokes), 7.4))
    cmap = plt.get_cmap("viridis")
    sm = None
    for n, s in enumerate(strokes):
        k = s["player"]
        ax = fig.add_subplot(1, len(strokes), n + 1, projection="3d")
        ic = sc.i(s["t"])
        lo, hi = sc.i(s["t"] - 0.6), sc.i(s["t"] + 0.5)
        c = sc.A[f"{k}_root"][ic]
        h = 1.4
        _setup3d(ax, (c[0] - h, c[0] + h), (c[1] - h, c[1] + h), (0.0, 2.4), 18, -60, 0.6)
        draw_court(ax, None)
        dom = "r" if sc.meta["players"][k]["style"]["handedness"] == "right" else "l"
        tt = sc.t[lo:hi + 1] - s["t"]
        for key, P, lw in (("head", sc.A[f"{k}_racket_head"][lo:hi + 1], 2.6),
                           ("wrist", sc.A[f"{k}_joints"][lo:hi + 1, J[f"{dom}_wrist"]], 1.4)):
            for j in range(len(P) - 1):
                ax.plot(*_proj(P[j:j + 2], None), color=cmap((tt[j] + 0.6) / 1.1), lw=lw)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-0.6, 0.5))
        for g in np.arange(-0.6, 0.51, 0.15):
            j = sc.i(s["t"] + g)
            draw_racket(ax, sc.racket(k, j), cmap((g + 0.6) / 1.1), None, alpha=0.55, lw=0.8)
        draw_skeleton(ax, sc.joints(k, ic), COL[k], None, lw=2.0, ms=12)
        draw_racket(ax, sc.racket(k, ic), DARK[k], None, lw=1.8, normal=True)
        b = sc.A["ball"][lo:hi + 1]
        ax.plot(*_proj(b, None), color=COL["ball_path"], lw=1.2)
        draw_ball(ax, sc.A["ball"][ic], None, s=60)
        draw_events(ax, sc, s["t"] - 1e-3, s["t"] + 1e-3, None, s=160)
        ax.set_title(f"Player {k}: {s['kind']} ({s['hands']}-handed), contact at t = {s['t']:.2f} s", fontsize=9.5)
    cb = fig.colorbar(sm, ax=fig.axes, shrink=0.55, pad=0.02, location="right")
    cb.set_label("time relative to racket contact (s)  ·  thick = racket-head centre, thin = wrist")
    fig.legend(handles=legend_handles(True)[:5], loc="lower center", ncol=5, fontsize=7.6, frameon=False,
               bbox_to_anchor=(0.45, 0.03))
    fig.subplots_adjust(left=0.0, right=0.88, top=0.86, bottom=0.1, wspace=0.0)
    style.frame(fig, "Swing paths: how does the racket travel through contact?",
                "Colour = time (purple = backswing, yellow = follow-through). Faint rackets every 0.15 s. "
                "The swing shape is a hand-written rule, so this shows the rule, not a learned swing.",
                sc.label(), sc.footer())
    cap = ("**Question:** how do the racket head and the wrist move around a contact?\n\n"
           "**How to read it:** each panel is a 3D close-up of one stroke. The thick coloured line is the "
           "racket-head centre, the thin one the wrist; colour = time from 0.6 s before to 0.5 s after contact "
           "(colour bar). The star marks the contact, the lime dot the ball.\n\n"
           "**What it can't prove:** the swing is PROCEDURAL (key poses joined by a smooth curve, hands placed "
           "by inverse kinematics). It shows that the code keeps the racket in the hand and on the ball; it "
           "says nothing about how real players swing.")
    return _save(fig, out, cap, rc)


def diagnostics(sc: Scene, met: dict, rc: RenderConfig, out: Path) -> list[Path]:
    from rogernet.skeleton.body import bone_lengths
    from rogernet.skeleton.metrics import ball_flight_residual
    t = sc.t
    fig, axs = plt.subplots(2, 2, figsize=(13, 8.6))
    ax = axs[0, 0]
    for k in ("A", "B"):
        bl = bone_lengths(sc.A[f"{k}_joints"])
        dev = np.abs(bl - np.median(bl, 0)).max(1) * 1000
        ax.plot(t, dev, color=COL[k], lw=1.2, label=f"Player {k}")
    ax.set_ylabel("largest bone-length change (mm)")
    ax.set_xlabel("time (s)")
    ax.set_title("(a) Do bones keep their length?", fontsize=10)
    ax.legend(fontsize=8)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    ax = axs[0, 1]
    k = "A"
    ank = sc.A[f"{k}_joints"][:, J["r_ankle"]]
    sp = np.r_[np.nan, np.linalg.norm(np.diff(ank[:, :2], axis=0), axis=1) / np.diff(t)]
    w = (t >= 1.0) & (t <= 4.0)
    ax.plot(t[w], ank[w, 2] * 100, color=COL[k], lw=1.4, label="right-ankle height (cm)")
    ground = ank[:, 2] <= ank[:, 2].min() + 0.02
    ax.fill_between(t[w], 0, 30, where=ground[w], color="#cccccc", alpha=0.5, step="mid", label="counted as on the ground")
    ax2 = ax.twinx()
    ax2.plot(t[w], sp[w], color="#444444", lw=0.9, ls="--", label="horizontal ankle speed (m/s)")
    ax2.set_ylabel("ankle speed (m/s), dashed")
    ax.set_ylabel("ankle height (cm), solid")
    ax.set_xlabel("time (s)")
    ax.set_title("(b) Player A's right foot: planted (grey) vs stepping", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left")
    ax = axs[1, 0]
    rows = [(k, c) for k in ("A", "B") for c in met["players"][k]["contacts"]]
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [c["head_to_ball_m"] * 100 for _, c in rows], 0.4, color=[COL[k] for k, _ in rows],
           label="racket-head centre ↔ ball centre")
    ax.bar(x + 0.2, [c["ball_to_string_plane_m"] * 100 for _, c in rows], 0.4, color="white",
           edgecolor=[COL[k] for k, _ in rows], hatch="///", label="ball centre ↔ string plane")
    ax.axhline(sc.rm.head_half_wid_m * 100, color="#666666", ls=":", lw=1)
    ax.text(len(rows) - 0.5, sc.rm.head_half_wid_m * 100 + 0.4, "head half-width", fontsize=7, ha="right", color="#666666")
    ax.set_xticks(x, [f"{k}\n{c['t']:.1f}s" for k, c in rows], fontsize=7)
    ax.set_ylabel("distance at contact (cm)")
    ax.set_title("(c) Is the racket on the ball at every contact?", fontsize=10)
    ax.legend(fontsize=7.5)
    ax = axs[1, 1]
    res, free = ball_flight_residual(t, sc.A["ball"], sc.meta["events"])
    ax.semilogy(t, np.where(free, res, np.nan), color=COL["ball_path"], lw=1.0)
    for e in sc.events():
        ax.axvline(e["t"], color="black" if e["type"] == "bounce" else COL[e["player"]], lw=0.6,
                   ls=":" if e["type"] == "bounce" else "-", alpha=0.6)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("|a − (g − k|v|v)|  (m/s²), log scale")
    ax.set_title("(d) Ball free-flight residual (impacts excluded; lines = events)", fontsize=10)
    fig.subplots_adjust(left=0.07, right=0.93, top=0.86, bottom=0.11, hspace=0.38, wspace=0.32)
    style.frame(fig, "Is the synthetic scene physically consistent?",
                "Checks computed from the SAVED motion file. Passing them means 'no impossible motion', "
                "not 'realistic tennis'.", sc.label(), sc.footer())
    pa, pb = met["players"]["A"], met["players"]["B"]
    cap = ("**Question:** does the saved scene break any basic physical rule?\n\n"
           f"**(a)** Largest change of any bone's length over time. Measured max: A {pa['bone_dev_max_mm']:.2g} mm, "
           f"B {pb['bone_dev_max_mm']:.2g} mm (rounding level), because the animator only uses fixed-length chains "
           "and inverse kinematics. Real pose estimates will NOT look like this.\n\n"
           "**(b)** Player A's right ankle: solid = height, dashed = horizontal speed, grey = counted as on the "
           f"ground. Foot sliding while on the ground: mean {pa['foot_slide_mean_cm_s']:.2f} cm/s (A), "
           f"{pb['foot_slide_mean_cm_s']:.2f} cm/s (B).\n\n"
           "**(c)** At each racket contact: distance from the racket-head centre and from the string plane to the "
           "ball centre. About 3.4 cm = one ball radius means the strings touch the ball's surface (by design).\n\n"
           "**(d)** How far the saved ball's acceleration is from gravity + air drag, outside impacts. Small values "
           "come from finite differences of a numerically simulated path. It shows the ball obeys the stated "
           "equation; it does not show the equation matches real balls (no spin, no wind).")
    return _save(fig, out, cap, rc)


def write_mp4(sc: Scene, rc: RenderConfig, out: Path, *, fps_out: int = 25, view: str = "broadcast") -> Path:
    """Optional offline video from the same saved numbers (needs ffmpeg on PATH)."""
    from matplotlib.animation import FFMpegWriter
    step = max(1, int(round(sc.meta["fps"] / fps_out)))
    fig = plt.figure(figsize=(9.6, 5.4), dpi=120)
    ax = fig.add_subplot(111, projection="3d")
    writer = FFMpegWriter(fps=fps_out, metadata={"title": "RogerNet synthetic skeletal rally", "comment": sc.label()})
    out.parent.mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(out), dpi=120):
        for i in range(0, len(sc.t), step):
            ax.cla()
            scene_at(ax, sc, i, view, rc, ghosts=False,
                     title=f"t = {sc.t[i]:.2f} s · {style.LABELS.get(sc.label(), sc.label())} · procedural poses")
            fig.subplots_adjust(left=0, right=1, top=0.95, bottom=0.0)
            writer.grab_frame()
    plt.close(fig)
    return out


def _caption_view(view: str, sc: Scene, i: int) -> str:
    what = {"broadcast": "a TV-like perspective from behind Player A",
            "overhead": "a top-down tactical map (x along the court, y across)",
            "side": "the side of the court, so the ball's height is easy to read",
            "mocap": "a close-up oblique view of one player, like a motion-capture lab viewer",
            "overview": "four viewpoints of the same moment"}[view]
    return (f"**Question:** where are both players, their rackets and the ball at t = {sc.t[i]:.2f} s?\n\n"
            f"**How to read it:** the scene is drawn from {what}. Dots = joints, lines = bones, the dark loop on a "
            "stick = the racket (head rim + handle, attached at the hand). The lime dot is the ball; its recent path "
            "is a solid line, stars mark racket contacts and x marks court bounces. Faint figures show earlier "
            "poses. Units are metres; no axis is stretched.\n\n"
            "**What it can't prove:** this is a SYNTHETIC scene. The ball and the players' court positions come "
            "from the rally simulator; the body poses and racket angles come from hand-written animation rules "
            "(procedural, illustrative). Nothing here is measured or learned.")
