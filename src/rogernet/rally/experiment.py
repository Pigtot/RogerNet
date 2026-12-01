# ------------------------------------------------------------
# experiment.py — the Rally Continuation commands (one command per milestone).
#
#   python -m rogernet rally demo  --k 1 --seed 0     # R1: one coherent synthetic continuation
#   python -m rogernet rally demo  --k 3 --seed 0     # R2: three sampled rally continuations
#   python -m rogernet rally train configs/rally_joint.yaml --seed 0   # R3: learned joint model
#   python -m rogernet rally render <forecast.json> [--truth truth.json]   # re-render saved files
#
# Every demo writes to runs/rally_demo/<time>_k<K>_seed<N>/:
#   forecast.json (saved FIRST) → truth.json (revealed after, hash-bound) → figures/ → report.pdf
#   render_config.json, run_info.json
# ------------------------------------------------------------

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from rogernet.config import project_root
from rogernet.rally import forecast_io as fio
from rogernet.rally import render, report, schema
from rogernet.rally.estimate import estimate_state
from rogernet.rally.procedural import procedural_candidates
from rogernet.rally.sensor import RallySensor, observe_rally
from rogernet.rally.world import WorldConfig, simulate_rally

DEMO_STREAM = 1_000_000    # demo rallies use their own random stream, disjoint from training data


def _log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def pick_demo(seed: int, cfg: WorldConfig, sensor: RallySensor, cutoff_after_s: float, min_future_contacts: int):
    """Declared example-selection rule (picks WHICH rally to show, not a score):
    the first demo rally whose cutoff — the first sample after `cutoff_after_s` where the state
    estimate succeeds — is followed by ≥ `min_future_contacts` true contacts (so contacts can be shown)."""
    for i in range(500):
        rally = simulate_rally(cfg, np.random.default_rng([seed, DEMO_STREAM + i]))
        obs = observe_rally(rally, sensor, np.random.default_rng([seed, DEMO_STREAM + i, 1]))
        for c in np.where(rally.t >= cutoff_after_s)[0]:
            est = estimate_state(rally.t, obs, int(c), cfg.ball, cfg.player)
            if est.ok:
                break
        else:
            continue
        t0 = float(rally.t[c])
        future = [e for e in rally.events if e["type"] == "contact" and e["t"] > t0]
        if len(future) >= min_future_contacts:
            return i, rally, obs, int(c), est
    raise RuntimeError("no demo rally matched the selection rule")


def demo(k: int = 3, seed: int = 0, cutoff_after_s: float = 1.6, max_contacts: int = 3, horizon_s: float = 3.0,
         out_root: Path | None = None) -> Path:
    cfg, sensor, rc = WorldConfig(), RallySensor(), render.RenderConfig()
    out = (out_root or project_root() / "runs" / "rally_demo") / f"{datetime.now():%Y%m%d-%H%M%S}_k{k}_seed{seed}"
    out.mkdir(parents=True)
    i, rally, obs, c, est = pick_demo(seed, cfg, sensor, cutoff_after_s, min_future_contacts=2)
    t0 = float(rally.t[c])
    _log(f"demo rally {i}, cutoff t0 = {t0:.2f} s; state: {est.note}")

    # ---- 1. predict (sees only samples 0..c)
    cands = procedural_candidates(est, cfg, K=k, seed=seed, max_contacts=max_contacts, horizon_s=horizon_s)
    last = fio.last_observed(obs, c)
    candidates = [fio.candidate_from_rollout(cid, roll, rule, last) for cid, roll, rule in cands]
    fc = fio.base_forecast(
        scenario_id=f"synthetic-rally{i:03d}-cut{t0:.2f}s", seed=seed, t0=t0,
        observed=fio.observed_block(rally.t, obs, c),
        model={"name": "procedural event rollout", "kind": "procedural baseline (hand-written rules, not learned)",
               "checkpoint": None, "parts": {
                   "state at cutoff": "drag+gravity fit to the observed ball track since the last detected event",
                   "ball flight": "physics (gravity + quadratic drag), explicit bounce reset, net stop",
                   "who reaches the ball": "running model (top speed, acceleration, reaction delay, reach)",
                   "shot choice": "simulator's shot policy (the procedural part)"}},
        inputs={"source": "synthetic world: rogernet.rally.world", "world_seed": [seed, DEMO_STREAM + i],
                "sensor_seed": [seed, DEMO_STREAM + i, 1], "world_config": cfg.as_dict(), "sensor": sensor.as_dict(),
                "state_estimate": {"note": est.note, **{k_: v for k_, v in est.diagnostics.items()
                                                        if k_ != "events_seen"},
                                   "events_seen_in_prefix": est.diagnostics.get("events_seen", [])}},
        quantities=fio.synthetic_quantities(sensor.as_dict(), "physics + procedural event rules"),
        candidates=candidates,
        display_rule=(f"all K = {k} candidates, in the fixed order A{', B, C' if k == 3 else ''}; the order is set by "
                      "the declared first-shot class, never by closeness to the truth"),
        uncertainty={"ball_velocity_std_m_s": est.diagnostics.get("ball_velocity_std_m_s"),
                     "state_fit_rms_m": est.diagnostics.get("fit_rms_m"),
                     "scenario_spread": "the spread between candidates shows how different futures can be; it is NOT "
                                        "a confidence interval and carries no probabilities",
                     "grows_with_horizon": "each future racket contact is a new player decision, so uncertainty "
                                           "grows sharply after the first predicted contact"},
        limitations=["synthetic world: the procedural forecaster shares the simulator's rules (upper-bound reference)",
                     "volleys, serves, spin and net-cord continuations are excluded",
                     "players are ground points; no racket or body pose is predicted",
                     "first predicted shot has no execution error, so early unforced errors are under-predicted"],
        horizon={"max_future_contacts": max_contacts, "time_limit_s": horizon_s})
    sha = schema.save_forecast(out / "forecast.json", fc)
    _log(f"forecast saved (sha256 {sha[:12]}…) with {k} candidate(s)")

    # ---- 2. reveal the truth (only now)
    t_end = max(float(cc["t"][-1]) for cc in candidates)
    schema.save_truth(out / "truth.json", out / "forecast.json", fio.truth_block(rally, t0, t_end))

    # ---- 3. render from the files on disk only
    fc, truth = schema.load_pair(out / "forecast.json", out / "truth.json")
    (out / "render_config.json").write_text(json.dumps(rc.as_dict(), indent=1))
    figs = render.render_all(fc, out / "figures", rc, truth)
    pdf = build_demo_report(fc, truth, figs, out)
    (out / "run_info.json").write_text(json.dumps({
        "command": f"python -m rogernet rally demo --k {k} --seed {seed}", "demo_rally": i, "cutoff_s": t0,
        "forecast_sha256": sha, "figures": {kk: [str(p.relative_to(out)) for p in v] for kk, v in figs.items()},
        "report": str(pdf.relative_to(out)),
        "flags": {cc["id"]: cc["flags"] for cc in fc["candidates"]}}, indent=1))
    latest = out.parent / f"latest_k{k}"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(out.name)
    _log(f"done → {out}")
    return out


def build_demo_report(fc: dict, truth: dict | None, figs: dict, out: Path) -> Path:
    K = len(fc["candidates"])
    descr = [fio.describe_candidate(fc, c) for c in fc["candidates"]]
    flags = sum(len(c["flags"]) for c in fc["candidates"])
    intro = [
        ("What this is", f"A computer watched a simulated tennis rally until the cutoff t0 = {fc['cutoff_s']:.2f} s "
         f"and then predicted how Player A, Player B and the ball continue — {K} complete future"
         f"{'s' if K > 1 else ''} (\"sampled rally continuations\"). Everything here is a SYNTHETIC experiment: "
         "the rally comes from our own simulator, so the true future is known exactly and can be revealed "
         "afterwards for checking."),
        ("What is learned, what is simulated, what is uncertain",
         "LEARNED: nothing in this demo. It is the procedural (rule-based) baseline that every learned model must "
         "be compared with. SIMULATED: the rally, the noisy camera detections, and the ball physics (gravity + air "
         "drag, a bounce rule, the net). ESTIMATED from the observations: the ball's current position and speed "
         "(a physics fit), who hit last, whether it has bounced, and the players' positions and speeds. "
         "UNCERTAIN: which shot each player will choose next. That is why there are several candidates: after "
         "every future racket contact the possibilities branch, so the forecast gets less certain the further it "
         "reaches."),
        ("How the candidates differ (computed from the saved forecast)", "\n".join(descr)),
        ("Checks", f"Consistency checks (ball teleporting, impossible running, contacts out of reach, wrong event "
         f"order) raised {flags} flag(s) across the candidates. Flags are reported, never silently repaired."),
        ("Rules that keep this honest", "The forecast was saved to forecast.json before the true future was written "
         "to truth.json (which carries the forecast's fingerprint). The figures are drawn only from those files. "
         "Candidates are unweighted (no probabilities are claimed) and always shown in the same declared order, so "
         "no candidate was picked for looking good or for matching the truth."),
    ]
    t0 = fc["cutoff_s"]
    entries = [{"png": figs["overview"][0], "title": "1. Court overview",
                "qa": {"What am I looking at?": "The court seen from above, in metres, with the net in the middle. "
                       "Coloured lines are the two players' paths on the ground; the thin black line is the ball's "
                       "shadow on the court. The strip underneath shows the ball's height above the court.",
                       "Observed or predicted?": f"Solid lines are detections up to the cutoff t0 = {t0:.2f} s "
                       "(filled A/B markers mark where they were at t0). Dashed lines are the saved forecast; stars "
                       "are predicted racket contacts and crosses predicted bounces.",
                       "What can it tell me, and what not?": "It shows whether the predicted continuation is a "
                       "coherent piece of tennis: the ball travels between the players and each contact happens where "
                       "a player is. It cannot tell you how likely each candidate is, and it is a simulated rally, "
                       "so it says nothing yet about real matches."}}]
    for c in fc["candidates"]:
        entries.append({"png": figs[f"storyboard_{c['id']}"][0], "title": f"2. Storyboard · {c['label']}",
                        "qa": {"What am I looking at?": "Snapshots of the same rally at fixed times after the "
                               "cutoff, read left-to-right, top-to-bottom. Every panel shows Player A (circle), "
                               "Player B (square) and the ball (yellow dot, with its height).",
                               "Observed or predicted?": "Only the first panel is observed (filled markers). All "
                               "later panels are drawn from the saved forecast (hollow markers, dashed trails). The "
                               "panel title names the current or next predicted event.",
                               "What can it tell me, and what not?": "It shows the order of predicted events: "
                               "flight, bounce, contact, and the point's end. The times are a model's guess; "
                               "storyboards of different candidates use identical timestamps so they can be compared "
                               "panel by panel."}})
    if "3d" in figs:
        entries.append({"png": figs["3d"][0], "title": "3. Static 3D view",
                        "qa": {"What am I looking at?": "The court from a fixed oblique camera with the ball's 3D "
                               "path and the players drawn as simple upright capsules (not body poses).",
                               "Observed or predicted?": "Solid = observed before the cutoff, dashed = predicted. "
                               "These 3D metres are SIMULATED; nothing was reconstructed from real video.",
                               "What can it tell me, and what not?": "It shows how high the ball flies over the net "
                               "and where it bounces. The height axis is stretched for readability, and capsules do "
                               "not show arm or leg motion, because no pose was predicted."}})
    if truth is not None:
        entries.append({"png": figs["overview_truth"][0], "title": "4a. Forecast versus what really happened",
                        "qa": {"What am I looking at?": "The court overview again, now with the true continuation "
                               "added as dotted grey lines.",
                               "Observed or predicted?": "Solid = observed before the cutoff, dashed = forecast "
                               "(saved first), dotted grey = truth revealed afterwards.",
                               "What can it tell me, and what not?": "One rally shows how a forecast can go right "
                               "or wrong. It is a single example, so it cannot measure accuracy; the evaluation "
                               "pages of the learned model do that over many held-out rallies."}})
        entries.append({"png": figs["comparison"][0], "title": "4b. Errors after the cutoff",
                        "qa": {"What am I looking at?": "Left: the distance between each forecast and the truth, "
                               "over time. Right: the signed sideways error on a zero-centred coolwarm scale (blue = "
                               "forecast too far toward −y, red = too far toward +y, white = right on).",
                               "Observed or predicted?": "Both panels compare saved forecasts with truth that was "
                               "revealed later. Dotted vertical lines mark TRUE racket contacts.",
                               "What can it tell me, and what not?": "Errors typically jump after the first future "
                               "contact, when a player's shot choice can differ from the forecast. One rally is an "
                               "illustration; it is not an accuracy statistic."}})
    return report.build_pdf(out / "report.pdf", "Rally Continuation: synthetic demo", intro, entries,
                            "SYNTHETIC EXPERIMENT · procedural baseline · " + fc["scenario_id"],
                            page_png_dir=out / "report_pages")


def rerender(forecast: Path, truth: Path | None, out_dir: Path | None = None) -> Path:
    fc, tr = schema.load_pair(forecast, truth)
    out = out_dir or forecast.parent / "figures_rerender"
    rc_path = forecast.parent / "render_config.json"
    rc = render.RenderConfig(**json.loads(rc_path.read_text())) if rc_path.exists() else render.RenderConfig()
    render.render_all(fc, out, rc, tr)
    return out
