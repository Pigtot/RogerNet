# ------------------------------------------------------------
# experiment.py — `python -m rogernet skeleton ...`
#
#   skeleton demo [--seed N] [--mp4]   Milestone A: synthetic rally → procedural skeletons + rackets
#                                      → motion.npz/json (saved FIRST) → metrics → figures (→ MP4)
#   skeleton render <run_dir> [--mp4]  redraw every figure from the saved motion files only
#
# Output: runs/skeleton_synthetic/<time>_seed<N>/ (+ `latest` symlink):
#   motion.npz, motion.json, metrics.json, render_config.json, run_info.json (timings), figures/
# ------------------------------------------------------------

from __future__ import annotations

import json
import os
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from rogernet.config import project_root
from rogernet.rally.world import WorldConfig, simulate_rally
from rogernet.skeleton import metrics as M
from rogernet.skeleton import motion_io, render3d
from rogernet.skeleton.animate import AnimConfig, animate

DEMO_STREAM = 3_000_000      # its own random stream: disjoint from rally training/demo data


def _log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def pick_rally(seed: int, wcfg: WorldConfig, acfg: AnimConfig, min_contacts: int = 5):
    """Declared display-selection rule (chooses WHICH rally to show, not a score): the first rally in
    the demo stream with ≥ `min_contacts` contacts, a forehand by A and a two-handed backhand by B,
    so both stroke styles appear."""
    for i in range(300):
        rally = simulate_rally(wcfg, np.random.default_rng([seed, DEMO_STREAM + i]))
        if sum(e["type"] == "contact" for e in rally.events) < min_contacts:
            continue
        anim = animate(rally, acfg)
        ok_a = any(s["player"] == "A" and s["kind"] == "forehand" for s in anim["strokes"])
        ok_b = any(s["player"] == "B" and s["hands"] == 2 for s in anim["strokes"])
        if ok_a and ok_b:
            return i, rally, anim
    raise RuntimeError("no rally matched the selection rule")


def demo(seed: int = 0, mp4: bool = False, out_root: Path | None = None) -> Path:
    wcfg, acfg, rc = WorldConfig(), AnimConfig(), render3d.RenderConfig()
    out = (out_root or project_root() / "runs" / "skeleton_synthetic") / f"{datetime.now():%Y%m%d-%H%M%S}_seed{seed}"
    out.mkdir(parents=True)
    timings = {}
    t0 = time.perf_counter()
    i, rally, anim = pick_rally(seed, wcfg, acfg)
    timings["select_simulate_animate_s"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    anim = animate(rally, acfg)
    timings["animate_one_rally_s"] = time.perf_counter() - t1
    _log(f"rally {i}: {len(anim['t'])} frames, {len(anim['strokes'])} strokes, ends: {rally.end_reason}")

    meta = {
        "label": "synthetic", "scenario_id": f"synthetic-skeletal-rally{i:03d}", "random_seed": [seed, DEMO_STREAM + i],
        "fps": acfg.fps, "cutoff_s": None,
        "note": "Milestone A: no forecast here. Everything is simulated (ball, ground paths, events) or "
                "procedural (body poses, racket orientation). Nothing is measured or learned.",
        "players": {k: {"label": f"Player {k}", "colour": render3d.COL[k],
                        "half": "near (x < 0)" if k == "A" else "far (x > 0)",
                        "style": anim["players"][k]["style"]} for k in ("A", "B")},
        "provenance": {
            "ball": "simulated (rogernet.rally.world: gravity + drag, bounce reset, no spin)",
            "player_root": "simulated (rally simulator ground path) + procedural pelvis height",
            "joints": "procedural (hand-written animation rules + inverse kinematics; illustrative)",
            "racket_position": "procedural (butt attached to the racket-hand wrist)",
            "racket_orientation": "procedural (illustrative, not learned)",
            "events": "simulated", "strokes": "procedural (forehand/backhand from ball side + handedness)",
            "visibility": "simulated (all joints visible; synthetic)"},
        "events": rally.events, "end_reason": rally.end_reason, "winner": rally.winner,
        "strokes": anim["strokes"], "body_model": acfg.body.as_dict(), "racket_model": acfg.racket.as_dict(),
        "anim_config": acfg.as_dict(), "world_config": wcfg.as_dict(),
    }
    motion_io.save(out, motion_io.build_arrays(anim), meta)          # saved BEFORE any figure
    _log(f"saved {out / 'motion.npz'}")
    figs = rerender(out, mp4=mp4, timings=timings)
    _log(f"{len(figs)} figure files")
    latest = out.parent / "latest"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    os.symlink(out.name, latest)
    return out


def rerender(run_dir: Path, mp4: bool = False, timings: dict | None = None) -> list[Path]:
    run_dir = Path(run_dir).resolve()
    meta, A = motion_io.load(run_dir)
    rc = render3d.RenderConfig()
    timings = dict(timings or {})
    t0 = time.perf_counter()
    met = M.compute(meta, A)
    timings["metrics_s"] = time.perf_counter() - t0
    (run_dir / "metrics.json").write_text(json.dumps(met, indent=1) + "\n")
    (run_dir / "render_config.json").write_text(json.dumps(rc.as_dict(), indent=1) + "\n")
    sc = render3d.Scene(meta, A)
    fig_dir = run_dir / "figures"
    t1 = time.perf_counter()
    strokes = meta["strokes"]
    s_a = next(s for s in strokes if s["player"] == "A" and s["kind"] == "forehand")
    s_b = next(s for s in strokes if s["player"] == "B" and s["hands"] == 2)
    paths = []
    paths += render3d.camera_views(sc, sc.i(s_a["t"]), rc, fig_dir, focus="A")
    paths += render3d.camera_views(sc, sc.i(s_b["t"]), rc, fig_dir, focus="B")
    ev = [e for e in meta["events"] if e["type"] in ("contact", "bounce")][:8]
    paths += render3d.storyboard(
        sc, np.array([e["t"] for e in ev]), rc, fig_dir / "storyboard_rally",
        title="Storyboard: the rally, one panel per event",
        subtitle="Broadcast camera. Each panel is the moment of a contact or bounce (time in the panel title); "
                 f"faint figures = the {rc.ghost_s:.1f} s before.",
        caption=_cap_story("each racket contact and court bounce of the first part of the rally", "broadcast"))
    for s in (s_a, s_b):
        k = s["player"]
        times = s["t"] + np.array([-0.8, -0.55, -0.30, -0.12, 0.0, 0.22, 0.45, 0.85])
        paths += render3d.storyboard(
            sc, times, rc, fig_dir / f"storyboard_stroke_{k}", view="mocap", focus=k,
            title=f"Player {k}'s {s['kind']} ({s['hands']}-handed), step by step",
            subtitle="Motion-capture close-up at the animation's key moments: ready, unit turn, backswing, racket drop, "
                     "CONTACT, follow-through, finish, recovery.",
            caption=_cap_story(f"Player {k}'s {s['kind']} from preparation to recovery", "mocap"))
    paths += render3d.swing_paths(sc, [s_a, s_b], rc, fig_dir / "swing_paths")
    paths += render3d.diagnostics(sc, met, rc, fig_dir / "diagnostics")
    timings["render_static_s"] = time.perf_counter() - t1
    if mp4:
        t2 = time.perf_counter()
        paths.append(render3d.write_mp4(sc, rc, fig_dir / "rally_broadcast.mp4"))
        timings["render_mp4_s"] = time.perf_counter() - t2
    info = {"timings_s": timings, "machine": platform.machine(), "python": platform.python_version(),
            "command": "python -m rogernet skeleton demo|render", "figures": [p.name for p in paths]}
    (run_dir / "run_info.json").write_text(json.dumps(info, indent=1) + "\n")
    return paths


def _cap_story(what: str, view: str) -> str:
    return (f"**Question:** what happens during {what}?\n\n"
            f"**How to read it:** panels run left→right, top→bottom; each title gives the time in seconds since the "
            f"rally started ({view} camera). Blue = Player A, orange = Player B, dark loop = racket, lime dot = ball, "
            "star = racket contact, x = court bounce, faint figures = earlier poses.\n\n"
            "**What it can't prove:** this is SYNTHETIC. The ball and court positions come from the simulator; the "
            "poses and racket angles are procedural animation rules (illustrative, not learned, not measured).")
