# ------------------------------------------------------------
# render.py — deterministic static figures from a SAVED joint rally forecast.
#
# Input: forecast.json (+ truth.json only for the comparison page) + a RenderConfig.
# Output: PNG + PDF per view. Same files + same config → byte-identical PNGs (tested).
#
# The renderer only DRAWS numbers that are in the files. It never smooths, repairs, extends or
# re-orders a trajectory, never invents poses (players are drawn as labelled markers because the
# models predict ground positions only), and never picks a candidate using the truth.
#
# Visual language (never colour alone):
#   Player A  blue  #0072B2, circle marker, label "A"     Player B  vermillion #D55E00, square, "B"
#   ball      dark outline, yellow fill, small circle
#   observed = SOLID line, predicted = DASHED line, revealed truth = DOTTED grey line
#   contact = star (hitter's colour) + text, bounce = "x", net = "|", point end = "■ end" text
# Views: court overview (+ ball-height strip), storyboard (2 columns × 3 rows), static 3D,
# observed-vs-predicted comparison (signed errors on a zero-centred coolwarm scale).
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
from rogernet.rally.schema import unarr  # noqa: E402

COL = {"A": "#0072B2", "B": "#D55E00", "ball": "#1f1f1f", "ball_fill": "#E8C547", "truth": "#7a7a7a"}
MARK = {"A": "o", "B": "s"}
BOX = {"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.75}
EVENT_WORD = {"contact": "contact", "bounce": "court bounce", "net": "ball hits the net", "point_end": "point end"}


@dataclass
class RenderConfig:
    dpi: int = 150
    past_shown_s: float = 1.5          # how much observed history to draw before the cutoff
    storyboard_panels: int = 6
    storyboard_cols: int = 2
    trail_s: float = 0.4               # trailing path drawn in each storyboard panel
    view3d_elev: float = 24.0
    view3d_azim: float = -58.0
    height_stretch: float = 1.7        # 3D: height axis stretched so arcs are visible (declared)

    def as_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- reading the forecast


def _obs(fc: dict) -> dict:
    o = fc["observed"]
    return {"t": unarr(o["t"]), "ball": unarr(o["ball"], 3), "A": unarr(o["A"], 2), "B": unarr(o["B"], 2)}


def _cand(c: dict) -> dict:
    return {"t": unarr(c["t"]), "ball": unarr(c["ball"], 3) if c.get("ball") is not None else None,
            "A": unarr(c["A"], 2), "B": unarr(c["B"], 2), "events": c.get("events", []),
            "id": c["id"], "label": c["label"], "flags": c.get("flags", []),
            "events_predicted": c.get("events_predicted", True)}


def _truth(tr: dict) -> dict:
    return {"t": unarr(tr["t"]), "ball": unarr(tr["ball"], 3), "A": unarr(tr["A"], 2), "B": unarr(tr["B"], 2),
            "events": tr.get("events", [])}


def _footer(fc: dict) -> str:
    kinds = sorted({c.get("weight_kind", "") for c in fc["candidates"] if c.get("weight") is not None})
    wk = f" · weights = {kinds[0]}" if kinds else ""
    return (f"scenario {fc['scenario_id']} · seed {fc['random_seed']} · cutoff t0 = {fc['cutoff_s']:.2f} s · "
            f"model: {fc['model']['name']} · frame: court metres{wk}")


def _label(fc: dict) -> str:
    return "synthetic" if fc.get("data_label") == "synthetic" else fc.get("data_label", "synthetic")


# ---------------------------------------------------------------- drawing helpers


def draw_court(ax, *, net_lw: float = 2.2) -> None:
    ax.add_patch(plt.Rectangle((-15.5, -8), 31, 16, color="#e3ebe0", zorder=0))
    ax.add_patch(plt.Rectangle((-court.BASELINE_X, -court.DOUBLES_Y), 2 * court.BASELINE_X, 2 * court.DOUBLES_Y,
                               color="#c9dcc1", zorder=0.1))
    for (x0, y0), (x1, y1) in court.court_segments():
        ax.plot([x0, x1], [y0, y1], color="white", lw=1.3, zorder=0.2, solid_capstyle="butt")
    ax.plot([0, 0], [-court.NET_POST_Y, court.NET_POST_Y], color="#333333", lw=net_lw, zorder=0.3)
    ax.set_xlim(-15.5, 15.5)
    ax.set_ylim(-7.6, 7.6)
    ax.set_aspect("equal")
    ax.set_xlabel("x along the court (m)")
    ax.set_ylabel("y across (m)")
    ax.text(-13.6, 7.0, "A's half", fontsize=7.5, color=COL["A"], ha="center")
    ax.text(13.6, 7.0, "B's half", fontsize=7.5, color=COL["B"], ha="center")


def _visible_line(ax, t, xy, mask_t, **kw):
    """Draw a polyline through visible samples only (gaps stay gaps if longer than 0.1 s)."""
    ok = ~np.isnan(xy[:, 0]) & mask_t
    if ok.sum() < 2:
        return
    idx = np.where(ok)[0]
    breaks = np.where(np.diff(t[idx]) > 0.1)[0] + 1
    first = True
    for seg in np.split(idx, breaks):
        if len(seg) >= 2:
            ax.plot(xy[seg, 0], xy[seg, 1], **(kw if first else {k: v for k, v in kw.items() if k != "label"}))
            first = False


def _events_on_court(ax, events, t_max=None, fontsize=7.0, text=True):
    for e in events:
        if t_max is not None and e["t"] > t_max + 1e-9:
            continue
        p = e.get("pos")
        if e["type"] == "contact" and p is not None:
            ax.scatter(p[0], p[1], marker="*", s=170, color=COL[e["player"]], edgecolor="black", lw=0.6, zorder=6)
            if text:
                ax.annotate(f"{e['player']} hits {e['t']:.2f} s", (p[0], p[1]), xytext=(0, 10),
                            textcoords="offset points", ha="center", fontsize=fontsize, color=COL[e["player"]],
                            weight="bold", zorder=11, bbox=BOX)
        elif e["type"] == "bounce" and p is not None:
            ax.scatter(p[0], p[1], marker="x", s=45, color="black", lw=1.4, zorder=6)
            if text:
                ax.annotate(f"bounce {e['t']:.2f} s", (p[0], p[1]), xytext=(0, -12), textcoords="offset points",
                            ha="center", va="top", fontsize=fontsize - 0.5, color="#222222", zorder=11, bbox=BOX)
        elif e["type"] == "net" and p is not None:
            ax.scatter(p[0], p[1], marker="|", s=120, color="black", lw=2, zorder=6)


def _legend_handles(predicted: bool = True, truth: bool = False) -> list:
    h = [Line2D([], [], color=COL["A"], marker="o", ls="-", label="Player A observed"),
         Line2D([], [], color=COL["B"], marker="s", ls="-", label="Player B observed"),
         Line2D([], [], color=COL["ball"], marker="o", mfc=COL["ball_fill"], ls="-", lw=1, label="ball observed")]
    if predicted:
        h += [Line2D([], [], color=COL["A"], ls="--", label="Player A predicted"),
              Line2D([], [], color=COL["B"], ls="--", label="Player B predicted"),
              Line2D([], [], color=COL["ball"], ls="--", lw=1, label="ball predicted")]
    if truth:
        h += [Line2D([], [], color=COL["truth"], ls=":", lw=2, label="what really happened (revealed later)")]
    h += [Line2D([], [], marker="*", color="#555555", ls="", ms=11, label="racket contact"),
          Line2D([], [], marker="x", color="black", ls="", label="court bounce")]
    return h


def _draw_obs(ax, o, t0, past):
    m = o["t"] >= t0 - past
    for k in ("A", "B"):
        _visible_line(ax, o["t"][m], o[k][m], np.ones(m.sum(), bool), color=COL[k], lw=2.0, zorder=3)
    bm = ~np.isnan(o["ball"][m, 0])
    ax.plot(o["ball"][m][bm, 0], o["ball"][m][bm, 1], color=COL["ball"], lw=0.9, zorder=3)
    ax.scatter(o["ball"][m][bm, 0], o["ball"][m][bm, 1], s=7, color=COL["ball_fill"], edgecolor=COL["ball"],
               lw=0.4, zorder=4)


def _last_obs(o, key):
    ok = np.where(~np.isnan(o[key][:, 0]))[0]
    return o[key][ok[-1]] if len(ok) else None


def _draw_cutoff(ax, o):
    for k in ("A", "B"):
        p = _last_obs(o, k)
        if p is not None:
            ax.scatter(*p, s=110, marker=MARK[k], facecolor=COL[k], edgecolor="black", lw=1.0, zorder=8)
            ax.annotate(k, p, ha="center", va="center", fontsize=7, color="white", weight="bold", zorder=9)
    b = _last_obs(o, "ball")
    if b is not None:
        ax.scatter(b[0], b[1], s=160, facecolor="none", edgecolor="black", lw=1.2, zorder=8)
        ax.annotate("t0", (b[0], b[1]), xytext=(7, 7), textcoords="offset points", fontsize=7.5, weight="bold")


def _draw_pred(ax, c, ls="--", lw=1.7, color_override=None, alpha=1.0):
    for k in ("A", "B"):
        ax.plot(c[k][:, 0], c[k][:, 1], ls=ls, lw=lw, color=color_override or COL[k], zorder=4, alpha=alpha)
        ax.scatter(*c[k][-1], s=55, marker=MARK[k], facecolor="white", edgecolor=color_override or COL[k], lw=1.4,
                   zorder=5, alpha=alpha)
    if c["ball"] is not None:
        ax.plot(c["ball"][:, 0], c["ball"][:, 1], ls=ls, lw=1.0, color=color_override or COL["ball"], zorder=4,
                alpha=alpha)


def _end_text(c) -> str:
    if c.get("events_predicted") is False:
        return "this model predicts positions only (no contacts, bounces or point end)"
    ends = [e for e in c["events"] if e["type"] == "point_end"]
    if ends:
        e = ends[0]
        w = f", point to Player {e['winner']}" if e.get("winner") else ""
        return f"predicted point end: {e['reason']} at {e['t']:.2f} s{w}"
    return "no point end predicted inside the horizon"


# ---------------------------------------------------------------- view 1: court overview


def court_overview(fc: dict, rc: RenderConfig, truth: dict | None = None):
    o = _obs(fc)
    t0 = fc["cutoff_s"]
    cands = [_cand(c) for c in fc["candidates"]]
    K = len(cands)
    ncol = 1 if K == 1 else min(K, 3)
    fig = plt.figure(figsize=(7.6 * ncol if K > 1 else 11.5, 7.6 if K > 1 else 9.8), dpi=rc.dpi)
    H = fig.get_size_inches()[1]
    gs = fig.add_gridspec(2, ncol, height_ratios=[3.0, 1.0], left=0.06, right=0.985, top=1 - 1.45 / H,
                          bottom=1.45 / H, hspace=0.42, wspace=0.16)
    tr = _truth(truth) if truth is not None else None
    for i, c in enumerate(cands):
        ax = fig.add_subplot(gs[0, i])
        draw_court(ax)
        _draw_obs(ax, o, t0, rc.past_shown_s)
        if tr is not None:
            for k in ("A", "B"):
                ax.plot(tr[k][:, 0], tr[k][:, 1], ls=":", lw=2.0, color=COL["truth"], zorder=3.5)
            ax.plot(tr["ball"][:, 0], tr["ball"][:, 1], ls=":", lw=1.2, color=COL["truth"], zorder=3.5)
        _draw_pred(ax, c)
        _events_on_court(ax, c["events"])
        _draw_cutoff(ax, o)
        w = fc["candidates"][i]
        wtxt = "unweighted" if w.get("weight") is None else f"model weight {w['weight']:.2f}"
        ax.set_title(f"{c['label']}  ·  {wtxt}\n{_end_text(c)}", fontsize=9.5)
        if c["flags"]:
            ax.text(0.01, 0.01, f"⚠ {len(c['flags'])} consistency flag(s): " + "; ".join(
                f"{f['check']}" for f in c["flags"][:3]), transform=ax.transAxes, fontsize=7, color="#a00000",
                va="bottom")
        # ball height strip: same x axis, height on y
        hx = fig.add_subplot(gs[1, i])
        m = o["t"] >= t0 - rc.past_shown_s
        bm = ~np.isnan(o["ball"][m, 0])
        hx.plot(o["ball"][m][bm, 0], o["ball"][m][bm, 2], color=COL["ball"], lw=0.9, marker="o", ms=2.2,
                mfc=COL["ball_fill"], mew=0.3, label="observed")
        if tr is not None:
            hx.plot(tr["ball"][:, 0], tr["ball"][:, 2], ls=":", lw=1.3, color=COL["truth"], label="revealed truth")
        if c["ball"] is not None:
            hx.plot(c["ball"][:, 0], c["ball"][:, 2], ls="--", lw=1.0, color=COL["ball"], label="predicted")
        hx.plot([0, 0], [0, court.NET_CENTRE_H], color="#333333", lw=2.2)
        for e in c["events"]:
            if e["type"] == "contact":
                hx.scatter(e["pos"][0], e["pos"][2], marker="*", s=90, color=COL[e["player"]], edgecolor="black",
                           lw=0.5, zorder=5)
            elif e["type"] == "bounce":
                hx.scatter(e["pos"][0], e["pos"][2], marker="x", s=30, color="black", zorder=5)
        hx.axhline(0, color="#777777", lw=0.8)
        hx.set_xlim(-15.5, 15.5)
        hx.set_ylim(-0.1, 3.2)
        hx.set_xlabel("x along the court (m)")
        hx.set_ylabel("ball height\nz (m)")
        hx.grid(alpha=0.25)
        hx.set_title("side view of the ball: height above the court (net drawn at x = 0)", fontsize=8.5)
    dur = max(float(c["t"][-1]) for c in cands) - t0
    fig.legend(handles=_legend_handles(truth=tr is not None), loc="lower center", ncol=5 if K > 1 else 4,
               fontsize=8.2, frameon=False, bbox_to_anchor=(0.5, 0.3 / H))
    style.frame(fig, "Where do both players and the ball go after the cutoff?" if K == 1 else
                f"{K} sampled rally continuations from the same cutoff",
                f"Top-down court (metres). Solid = observed up to t0 = {t0:.2f} s, dashed = forecast "
                f"(up to {dur:.1f} s after t0). Filled A/B markers = positions at t0, hollow = end of each forecast. "
                + ("Dotted grey = what really happened, revealed only after the forecast was saved." if tr is not None
                   else ""), _label(fc), _footer(fc))
    return fig


# ---------------------------------------------------------------- view 2: storyboard


def _state_at(arr_t, arr, t):
    """Value of a sampled array at time t (nearest sample at or before t; NaN if before start)."""
    if arr is None or len(arr_t) == 0 or t < arr_t[0] - 1e-9:
        return None
    i = int(np.searchsorted(arr_t, t + 1e-9, side="right")) - 1
    return arr[min(i, len(arr) - 1)]


def storyboard_times(fc: dict, rc: RenderConfig) -> np.ndarray:
    """Common panel timestamps for ALL candidates (cutoff → latest candidate end)."""
    t0 = fc["cutoff_s"]
    t_end = max(float(np.asarray(c["t"], float)[-1]) for c in fc["candidates"])
    return np.round(np.linspace(t0, t_end, rc.storyboard_panels), 2)


def _panel_event(c, t, dt_window):
    """The current or upcoming event label for a panel at time t (from saved events only)."""
    if t > c["t"][-1] + 1e-9:
        return "forecast ended here (" + _end_text(c).replace("predicted ", "") + ")"
    if c.get("events_predicted") is False:
        return "events not predicted by this model"
    prio = {"point_end": 0, "contact": 1, "net": 2, "bounce": 3}
    now = sorted([e for e in c["events"] if abs(e["t"] - t) <= 0.07], key=lambda e: prio[e["type"]])
    if now:
        e = now[0]
    else:
        up = [e for e in c["events"] if t < e["t"] <= t + dt_window]
        if not up:
            return "ball in flight"
        e = up[0]
        return "upcoming: " + _event_name(e) + f" in {e['t'] - t:.2f} s"
    return "now: " + _event_name(e)


def _event_name(e):
    if e["type"] == "contact":
        return f"Player {e['player']} contact"
    if e["type"] == "point_end":
        return f"predicted point end ({e['reason']})"
    return EVENT_WORD[e["type"]]


def storyboard(fc: dict, rc: RenderConfig, cand_index: int):
    o = _obs(fc)
    t0 = fc["cutoff_s"]
    c = _cand(fc["candidates"][cand_index])
    times = storyboard_times(fc, rc)
    step = float(times[1] - times[0]) if len(times) > 1 else 0.5
    cols = rc.storyboard_cols
    rows = int(np.ceil(len(times) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11.5, 3.25 * rows + 2.2), dpi=rc.dpi)
    H = 3.25 * rows + 2.2
    fig.subplots_adjust(left=0.06, right=0.985, top=1 - 1.45 / H, bottom=1.0 / H, hspace=0.42, wspace=0.12)
    for ax, t in zip(np.ravel(axes), times, strict=False):
        draw_court(ax)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(labelsize=7)
        # trails: observed (solid) before the cutoff, predicted (dashed) after
        lo = t - rc.trail_s
        for k in ("A", "B", "ball"):
            mo = (o["t"] >= lo) & (o["t"] <= min(t, t0))
            xy = o[k][mo]
            ok = ~np.isnan(xy[:, 0])
            ax.plot(xy[ok, 0], xy[ok, 1], color=COL[k], lw=1.6 if k != "ball" else 0.9, zorder=3)
            if c[k] is not None and t > t0:
                mp = (c["t"] >= max(lo, t0)) & (c["t"] <= t)
                ax.plot(c[k][mp, 0], c[k][mp, 1], color=COL[k], ls="--", lw=1.6 if k != "ball" else 0.9, zorder=3)
        _events_on_court(ax, [e for e in c["events"] if e["t"] <= t + 1e-9 and e["type"] != "point_end"],
                         text=False)
        src_c = t > t0 + 1e-9
        for k in ("A", "B"):
            p = _state_at(c["t"], c[k], t) if src_c else _last_obs(o, k)
            if p is not None:
                ax.scatter(*p, s=150, marker=MARK[k], facecolor=COL[k] if not src_c else "white",
                           edgecolor=COL[k], lw=2.0, zorder=8)
                ax.annotate(k, p, ha="center", va="center", fontsize=7.5, weight="bold",
                            color="white" if not src_c else COL[k], zorder=9)
        b = _state_at(c["t"], c["ball"], t) if src_c else _last_obs(o, "ball")
        if b is not None:
            ax.scatter(b[0], b[1], s=60, facecolor=COL["ball_fill"], edgecolor="black", lw=0.9, zorder=10)
            ax.annotate(f"ball z={b[2]:.1f} m", (b[0], b[1]), xytext=(6, 6), textcoords="offset points",
                        fontsize=7, zorder=10)
        what = "OBSERVED (cutoff)" if not src_c else "PREDICTED"
        ev = "cutoff: last observed frame" if not src_c else _panel_event(c, t, step)
        ax.set_title(f"t = {t:.2f} s  (t0 + {t - t0:.2f} s) · {what}\n{ev}", fontsize=8.8)
    for ax in np.ravel(axes)[len(times):]:
        ax.axis("off")
    fig.legend(handles=[Line2D([], [], marker="o", color=COL["A"], mfc="white", ls="", ms=9, label="Player A"),
                        Line2D([], [], marker="s", color=COL["B"], mfc="white", ls="", ms=9, label="Player B"),
                        Line2D([], [], marker="o", color="black", mfc=COL["ball_fill"], ls="", label="ball (z = height)"),
                        Line2D([], [], color="#444444", ls="-", label="observed trail"),
                        Line2D([], [], color="#444444", ls="--", label=f"predicted trail (last {rc.trail_s:.1f} s)"),
                        Line2D([], [], marker="*", color="#555555", ls="", ms=11, label="contact so far"),
                        Line2D([], [], marker="x", color="black", ls="", label="bounce so far")],
               loc="lower center", ncol=7, fontsize=7.8, frameon=False, bbox_to_anchor=(0.5, 0.3 / H))
    wt = fc["candidates"][cand_index]
    wtxt = "unweighted" if wt.get("weight") is None else f"model weight {wt['weight']:.2f}"
    style.frame(fig, f"Storyboard · {c['label']} ({wtxt})",
                "Same camera, court scale, colours and timestamps for every candidate. First panel = last observed "
                "frame (filled markers); later panels = the saved forecast (hollow markers).", _label(fc), _footer(fc))
    return fig


# ---------------------------------------------------------------- view 3: static 3D


def _court3d(ax):
    for (x0, y0), (x1, y1) in court.court_segments():
        ax.plot([x0, x1], [y0, y1], [0, 0], color="#8aa883", lw=0.9)
    yy = np.linspace(-court.NET_POST_Y, court.NET_POST_Y, 2)
    zz = np.array([0.0, 1.0])
    Y, Z = np.meshgrid(yy, zz)
    ax.plot_surface(np.zeros_like(Y), Y, Z * court.net_height(Y), color="#555555", alpha=0.25, lw=0)
    ax.plot([0, 0], [-court.NET_POST_Y, court.NET_POST_Y], [court.NET_POST_H, court.NET_POST_H], color="#333333", lw=1)


def _capsule(ax, p, color, ls="-", h=1.8, label=None):
    ax.plot([p[0], p[0]], [p[1], p[1]], [0, h], color=color, lw=5 if ls == "-" else 2.5, ls=ls, solid_capstyle="round")
    ax.scatter([p[0]], [p[1]], [h + 0.12], s=40, color=color if ls == "-" else "white", edgecolor=color, depthshade=False)
    if label:
        ax.text(p[0], p[1], h + 0.45, label, color=color, fontsize=7.5, ha="center", weight="bold")


def view_3d(fc: dict, rc: RenderConfig):
    o = _obs(fc)
    t0 = fc["cutoff_s"]
    cands = [_cand(c) for c in fc["candidates"]]
    K = len(cands)
    fig = plt.figure(figsize=(6.4 * K if K > 1 else 11, 6.6), dpi=rc.dpi)
    for i, c in enumerate(cands):
        ax = fig.add_subplot(1, K, i + 1, projection="3d")
        _court3d(ax)
        m = (o["t"] >= t0 - rc.past_shown_s)
        bo = o["ball"][m]
        ok = ~np.isnan(bo[:, 0])
        ax.plot(bo[ok, 0], bo[ok, 1], bo[ok, 2], color=COL["ball"], lw=1.4, label="ball observed")
        if c["ball"] is not None:
            ax.plot(c["ball"][:, 0], c["ball"][:, 1], c["ball"][:, 2], color=COL["ball"], lw=1.2, ls="--",
                    label="ball predicted")
            for e in c["events"]:
                if e["type"] in ("contact", "bounce"):
                    p = e["pos"]
                    ax.plot([p[0], p[0]], [p[1], p[1]], [0, p[2]], color="#999999", lw=0.6, ls=":")
                    ax.scatter([p[0]], [p[1]], [p[2]], marker="*" if e["type"] == "contact" else "x",
                               s=90 if e["type"] == "contact" else 30,
                               color=COL[e["player"]] if e["type"] == "contact" else "black", depthshade=False)
        for k in ("A", "B"):
            po = o[k][m]
            okp = ~np.isnan(po[:, 0])
            ax.plot(po[okp, 0], po[okp, 1], 0 * po[okp, 0], color=COL[k], lw=1.6)
            ax.plot(c[k][:, 0], c[k][:, 1], 0 * c[k][:, 0], color=COL[k], lw=1.4, ls="--")
            p0 = _last_obs(o, k)
            if p0 is not None:
                _capsule(ax, p0, COL[k], "-", label=f"{k} at t0")
            _capsule(ax, c[k][-1], COL[k], "--", label=f"{k} end")
        ax.set_xlim(-14, 14)
        ax.set_ylim(-7, 7)
        ax.set_zlim(0, 3.0)
        ax.set_box_aspect((28, 14, 3.0 * rc.height_stretch), zoom=1.08)
        ax.view_init(elev=rc.view3d_elev, azim=rc.view3d_azim)
        ax.set_xlabel("x along court (m)", fontsize=8, labelpad=6)
        ax.set_ylabel("y across (m)", fontsize=8, labelpad=4)
        ax.set_zlabel("height z (m)", fontsize=8, labelpad=2)
        ax.tick_params(labelsize=6.5)
        ax.set_title(f"{c['label']}", fontsize=10)
    fig.subplots_adjust(left=0.0, right=1.0, top=0.86, bottom=0.10, wspace=0.0)
    fig.legend(handles=[Line2D([], [], color=COL["ball"], label="ball observed (solid) / predicted (dashed)"),
                        Line2D([], [], color=COL["A"], lw=4, label="Player A (capsule = body, 1.8 m; not a pose)"),
                        Line2D([], [], color=COL["B"], lw=4, label="Player B (capsule = body, 1.8 m; not a pose)"),
                        Line2D([], [], marker="*", color="#555555", ls="", ms=10, label="contact (dotted drop line to the court)"),
                        Line2D([], [], marker="x", color="black", ls="", label="bounce")],
               loc="lower center", ncol=5, fontsize=7.8, frameon=False, bbox_to_anchor=(0.5, 0.045))
    style.frame(fig, "The same forecast in 3D: how high does the ball fly?",
                f"Fixed oblique camera. Height axis stretched {rc.height_stretch:.1f}× so arcs are visible. "
                "All 3D values are SIMULATED metres (synthetic truth for inputs, physics for the forecast), "
                "not reconstructed from video.", _label(fc), _footer(fc))
    return fig


# ---------------------------------------------------------------- view 4: observed vs predicted


def _interp_at(src_t, src, t):
    out = np.full((len(t), src.shape[1]), np.nan)
    for d in range(src.shape[1]):
        ok = ~np.isnan(src[:, d])
        if ok.sum() >= 2:
            inside = (t >= src_t[ok][0] - 1e-9) & (t <= src_t[ok][-1] + 1e-9)
            out[inside, d] = np.interp(t[inside], src_t[ok], src[ok, d])
    return out


def comparison(fc: dict, truth: dict, rc: RenderConfig):
    """Reveal what happened after the forecast was saved. Truth never touches the forecast."""
    tr = _truth(truth)
    t0 = fc["cutoff_s"]
    cands = [_cand(c) for c in fc["candidates"]]
    K = len(cands)
    fig = plt.figure(figsize=(12.5, 4.0 + 2.55 * K), dpi=rc.dpi)
    gs = fig.add_gridspec(K, 2, width_ratios=[1.0, 1.25], left=0.07, right=0.93,
                          top=1 - 1.5 / (4.0 + 2.55 * K), bottom=1.2 / (4.0 + 2.55 * K), hspace=0.55, wspace=0.18)
    vmax = 0.0
    signed = []
    for c in cands:
        rows = []
        for k, dim in (("A", 1), ("B", 1), ("ball", 1)):
            if c[k] is None:
                rows.append(np.full(len(c["t"]), np.nan))
                continue
            tv = _interp_at(tr["t"], tr[k], c["t"])        # truth only sampled at forecast times
            rows.append(c[k][:, dim] - tv[:, dim])
        signed.append(np.array(rows))
        vmax = max(vmax, float(np.nanmax(np.abs(signed[-1]))) if np.isfinite(signed[-1]).any() else 0.0)
    vmax = max(vmax, 0.05)
    im = None
    for i, c in enumerate(cands):
        ax = fig.add_subplot(gs[i, 0])
        for k in ("A", "B", "ball"):
            if c[k] is None:
                continue
            tv = _interp_at(tr["t"], tr[k], c["t"])
            err = np.linalg.norm(c[k] - tv, axis=1)
            ax.plot(c["t"] - t0, err, color=COL[k], ls="-" if k != "ball" else "--",
                    marker=MARK.get(k, "o"), markevery=max(1, len(err) // 8), ms=4,
                    label=f"{'Player ' + k if k != 'ball' else 'ball (3D)'}")
        for e in tr["events"]:
            if e["type"] == "contact" and e["t"] >= t0:
                ax.axvline(e["t"] - t0, color=COL[e["player"]], lw=0.8, ls=":")
        ax.set_xlabel("time after the cutoff (s)")
        ax.set_ylabel("distance error (m)")
        ax.set_title(f"{c['label']}: distance between forecast and truth", fontsize=9.5)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5, loc="upper left")
        hx = fig.add_subplot(gs[i, 1])
        im = hx.imshow(signed[i], aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax, interpolation="nearest",
                       extent=[0, c["t"][-1] - t0, 2.5, -0.5])
        hx.set_yticks([0, 1, 2], ["Player A", "Player B", "ball"])
        hx.set_xlabel("time after the cutoff (s)")
        hx.set_title(f"{c['label']}: signed sideways error y_pred − y_true (m)", fontsize=9.5)
        for e in tr["events"]:
            if e["type"] == "contact" and e["t"] >= t0 and e["t"] - t0 <= c["t"][-1] - t0:
                hx.axvline(e["t"] - t0, color="black", lw=0.8, ls=":")
    cax = fig.add_axes([0.945, 0.2, 0.012, 0.55])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("signed y error (m): blue = forecast too far to −y, red = too far to +y", fontsize=8)
    style.frame(fig, "What actually happened after the cutoff? (revealed after saving the forecast)",
                "Left: how far each forecast is from the truth over time. Right: signed sideways error, "
                "zero-centred coolwarm (white = right on). Dotted vertical lines = TRUE racket contacts. "
                "Candidates are shown in their saved order; none was chosen using the truth.",
                _label(fc), _footer(fc) + f" · truth bound to forecast sha256 {truth['forecast_sha256'][:12]}…")
    return fig


# ---------------------------------------------------------------- write everything


def save_fig(fig, stem: Path, dpi: int) -> list[Path]:
    """PNG + PDF without timestamps in the metadata → reproducible bytes."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    png, pdf = stem.with_suffix(".png"), stem.with_suffix(".pdf")
    fig.savefig(png, dpi=dpi, metadata={"Software": None})
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None})
    plt.close(fig)
    return [png, pdf]


def render_all(fc: dict, out_dir: Path, rc: RenderConfig, truth: dict | None = None) -> dict[str, list[Path]]:
    """All views for one forecast. Comparison only if truth is supplied."""
    style.apply()
    out = {"overview": save_fig(court_overview(fc, rc), out_dir / "court_overview", rc.dpi)}
    for i, c in enumerate(fc["candidates"]):
        out[f"storyboard_{c['id']}"] = save_fig(storyboard(fc, rc, i), out_dir / f"storyboard_{c['id']}", rc.dpi)
    if fc.get("quantities", {}).get("ball", {}).get("frame") == "court" and fc["candidates"][0].get("ball"):
        out["3d"] = save_fig(view_3d(fc, rc), out_dir / "view_3d", rc.dpi)
    if truth is not None:
        out["overview_truth"] = save_fig(court_overview(fc, rc, truth), out_dir / "court_overview_vs_truth", rc.dpi)
        out["comparison"] = save_fig(comparison(fc, truth, rc), out_dir / "comparison", rc.dpi)
    return out
