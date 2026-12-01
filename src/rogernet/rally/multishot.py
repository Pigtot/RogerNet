# ------------------------------------------------------------
# multishot.py — milestone R4: sampled rally continuations ACROSS future racket contacts.
#     python -m rogernet rally multishot --seed 0
#
# Two event-based rollouts (same steps: estimate state → physics flight + bounces → who reaches
# the ball → both players move → outgoing ball at each contact → repeat; ≤ 3 future contacts,
# ≤ 3.0 s), differing ONLY in who chooses the outgoing ball velocity:
#   procedural      the simulator's hand-written shot policy (labelled baseline, unweighted)
#   learned hybrid  the learned shot model (shot_model.py, MLX-trained mixture density network);
#                   candidate k = k-th highest-weight mode at the first predicted contact, later
#                   contacts use the top mode. Player running is still the procedural model.
# Reference: "no decision" = the ball flies on (physics, bounces, no contacts), players stand.
#
# Evaluation on held-out TEST rallies (same 3000-rally world and split as R3):
#   OPEN-LOOP  one cutoff, the whole 3 s continuation, nothing observed after the cutoff
#   UPDATED    re-forecast every 0.5 s with the new observations; at each time the newest
#              forecast is scored. Reported separately — never called open-loop.
#   per-agent error by horizon and by number of TRUE contacts crossed; first-contact timing,
#   location and hitter; point-end within horizon; consistency flags; joint best-of-3 with ONE
#   index; shot-model NLL + weight calibration.
# ------------------------------------------------------------

from __future__ import annotations

import csv
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from rogernet import envrecord
from rogernet.config import project_root
from rogernet.evaluation.metrics import cluster_bootstrap_mean
from rogernet.rally import forecast_io as fio
from rogernet.rally import render, schema
from rogernet.rally import shot_model as SM
from rogernet.rally.consistency import check_candidate
from rogernet.rally.dataset import simulate_many, split_rallies
from rogernet.rally.estimate import estimate_state
from rogernet.rally.flight import fly
from rogernet.rally.procedural import procedural_candidates
from rogernet.rally.sensor import RallySensor
from rogernet.rally.world import WorldConfig, continue_rally

HORIZON_S, MAX_CONTACTS, K, UPDATE_EVERY_S, CHAIN = 3.0, 3, 3, 0.5, 7
AG = ("ball", "A", "B")


def _log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def _grid(roll, n):
    """Rollout samples 1..n on the 1/fps grid (held at the last value if the rollout stopped early)."""
    def g(a):
        a = a[1: n + 1]
        return np.concatenate([a, np.repeat(a[-1:], n - len(a), 0)]) if len(a) < n else a
    return {"ball": g(roll.ball), "A": g(roll.players["A"]), "B": g(roll.players["B"])}


def learned_candidates(est, cfg, model: SM.ShotModel):
    out = []
    for r in range(K):
        roll = continue_rally(est.state, cfg, model.chooser(r), max_contacts=MAX_CONTACTS, horizon_s=HORIZON_S)
        first = next((e for e in roll.events if e["type"] == "contact"), None)
        out.append(("ABC"[r], roll, f"first predicted shot = shot-model mode with weight rank {r}; later shots = top mode",
                    None if first is None else first.get("mode_weight")))
    return out


def no_decision(est, cfg, n):
    st = est.state
    path = fly(st.ball_pos, st.ball_vel, HORIZON_S, 1 / cfg.fps, cfg.ball, max_bounces=2 - st.bounces_since_contact)
    b = path.pos[1: n + 1]
    b = np.concatenate([b, np.repeat(b[-1:], n - len(b), 0)]) if len(b) < n else b
    return {"ball": b[None], "A": np.repeat(st.players["A"][None, None], n, 1), "B": np.repeat(st.players["B"][None, None], n, 1)}


def _forecast_job(args):
    """All methods for one (rally, cutoff). Returns per-step errors, event summaries, flags."""
    rid, c, rally, obs, ckpt, seed, cfg = args
    est = estimate_state(rally.t, obs, c, cfg.ball, cfg.player)
    if not est.ok:
        return {"rid": rid, "c": c, "ok": False, "note": est.note}
    fps = cfg.fps
    n = round(HORIZON_S * fps)
    t0 = rally.t[c]
    tf = t0 + np.arange(1, n + 1) / fps
    valid = tf <= rally.t[-1] + 1e-9
    truth = {"ball": rally.ball, "A": rally.players["A"], "B": rally.players["B"]}
    tr = {k: v[c + 1: c + 1 + n] for k, v in truth.items()}
    m = int(valid.sum())
    true_ev = [e for e in rally.events if t0 < e["t"] <= t0 + HORIZON_S + 1e-9]
    true_contacts = [e for e in true_ev if e["type"] == "contact"]
    true_end = next((e for e in true_ev if e["type"] == "point_end"), None)
    tc = np.array([e["t"] for e in true_contacts])
    crossed = np.array([(tc <= t).sum() for t in tf])
    model = SM.ShotModel(ckpt)
    res = {"rid": rid, "c": c, "ok": True, "t0": float(t0), "valid": valid, "crossed": crossed,
           "true_first_contact": None if not true_contacts else
           {"t": true_contacts[0]["t"] - t0, "pos": true_contacts[0]["pos"], "player": true_contacts[0]["player"]},
           "true_end": None if true_end is None else {"t": true_end["t"] - t0, "reason": true_end["reason"]},
           "methods": {}}
    last = fio.last_observed(obs, c)
    for name, cands in (("procedural", [(a, b, d, None) for a, b, d in procedural_candidates(
            est, cfg, K=K, seed=seed, max_contacts=MAX_CONTACTS, horizon_s=HORIZON_S)]),
            ("learned hybrid", learned_candidates(est, cfg, model))):
        err = np.full((K, 3, n), np.nan)
        firsts, ends, flags, weights = [], [], [], []
        for kk, (_, roll, _, wgt) in enumerate(cands):
            g = _grid(roll, n)
            for j, a in enumerate(AG):
                err[kk, j, :m] = np.linalg.norm(g[a][:m] - tr[a][:m], axis=1)
            fc_ = next((e for e in roll.events if e["type"] == "contact"), None)
            firsts.append(None if fc_ is None else {"t": fc_["t"] - t0, "pos": fc_["pos"], "player": fc_["player"]})
            pe = next((e for e in roll.events if e["type"] == "point_end"), None)
            ends.append(None if pe is None else {"t": pe["t"] - t0, "reason": pe["reason"]})
            flags.append(len(check_candidate(roll.t, roll.ball, roll.players, roll.events, last_obs=last)))
            weights.append(wgt)
        res["methods"][name] = {"err": err, "first": firsts, "end": ends, "flags": flags, "weights": weights}
    nd = no_decision(est, cfg, n)
    e = np.full((1, 3, n), np.nan)
    for j, a in enumerate(AG):
        e[0, j, :m] = np.linalg.norm(nd[a][0, :m] - tr[a][:m], axis=1)
    res["methods"]["no decision (ball flies on, players stand)"] = {"err": e}
    return res


# ---------------------------------------------------------------- aggregation helpers


def _single(name, err):
    """(3, n) single-forecast error: learned = top-weight candidate (rank 0 = 'A'); procedural =
    mean over its unweighted scenarios; reference has one candidate."""
    if name != "procedural":
        return err[0]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)        # all-NaN steps after the rally ended
        return np.nanmean(err, axis=0)


def _joint_best(err, upto):
    score = np.nanmean(err[:, :, :upto], axis=(1, 2))
    return err[int(np.nanargmin(score))]


def run(seed: int = 0, n_rallies: int = 3000, quick: bool = False) -> Path:
    if quick:
        n_rallies = 150
    cfg, sensor = WorldConfig(), RallySensor()
    out = project_root() / "runs" / ("rally_multishot" + ("_quick" if quick else "")) / \
        f"{datetime.now():%Y%m%d-%H%M%S}_seed{seed}"
    for d in ("data", "logs", "checkpoints", "figures"):
        (out / d).mkdir(parents=True, exist_ok=True)
    (out / "environment.json").write_text(json.dumps(envrecord.collect(), indent=1))
    t_run = time.perf_counter()
    _log(f"simulating {n_rallies} rallies (same world, seed and split rule as R3)")
    rallies = simulate_many(n_rallies, seed, cfg, sensor)
    splits = split_rallies(n_rallies, np.random.default_rng([seed, 7]))
    (out / "splits.json").write_text(json.dumps({k: v.tolist() for k, v in splits.items()}))

    # ---- learned shot model (MLX), trained on train contacts, checkpoint on val
    X, Y = {}, {}
    for s in ("train", "val", "test"):
        xs, ys = zip(*(SM.contacts_from_rally(rallies[i][0]) for i in splits[s]), strict=True)
        X[s], Y[s] = np.concatenate(xs), np.concatenate(ys)
    _log(f"contacts: train {len(X['train'])}, val {len(X['val'])}, test {len(X['test'])}")
    info = SM.train(X, Y, out, seed=seed, epochs=30 if quick else 300)
    model = SM.ShotModel(out / "checkpoints")
    nll = model.nll(X["test"], Y["test"])
    mu, sig, w = model.predict(X["test"])
    ll = (-0.5 * ((Y["test"][:, None] - mu) / sig) ** 2 - np.log(sig)).sum(-1)
    best_mode = ll.argmax(1)                                          # mode that explains the true shot best
    conf, hit = w.max(1), (w.argmax(1) == best_mode).astype(float)
    edges = np.linspace(1 / K, 1, 8)
    rel, ece = [], 0.0
    for i in range(7):
        mm = (conf >= edges[i]) & ((conf < edges[i + 1]) | (i == 6))
        if mm.sum():
            rel.append([float(conf[mm].mean()), float(hit[mm].mean()), int(mm.sum())])
            ece += mm.mean() * abs(conf[mm].mean() - hit[mm].mean())
    shot_eval = {**info, "test_nll_nats_per_contact_m_s": float(nll.mean()), "weight_reliability": rel,
                 "weight_ece": float(ece), "single_gaussian_reference_nll": float(
                     (0.5 * np.log(2 * np.pi * Y["train"].var(0)) + 0.5 * ((Y["test"] - Y["train"].mean(0)) ** 2 /
                                                                         Y["train"].var(0))).sum(1).mean())}
    _log(f"shot model: test NLL {shot_eval['test_nll_nats_per_contact_m_s']:.2f} nats/contact "
         f"(one-Gaussian reference {shot_eval['single_gaussian_reference_nll']:.2f}), weight ECE {ece:.3f}")

    # ---- forecasts on test rallies: chains of cutoffs every 0.5 s (open-loop + updated)
    jobs = []
    step = round(UPDATE_EVERY_S * cfg.fps)
    for rid in splits["test"]:
        rally, obs = rallies[int(rid)]
        c0 = int(np.searchsorted(rally.t, 1.0))
        for j in range(CHAIN):
            c = c0 + j * step
            if c < len(rally.t) - 1:
                jobs.append((int(rid), c, rally, obs, out / "checkpoints", seed, cfg))
    _log(f"{len(jobs)} forecasts (procedural + learned hybrid + reference) on {len(splits['test'])} test rallies")
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as ex:
        res = list(ex.map(_forecast_job, jobs, chunksize=4))
    ok = [r for r in res if r["ok"]]
    _log(f"state estimated for {len(ok)} / {len(res)} cutoffs")
    summary = aggregate(ok, res, cfg.fps, out)
    summary.update({"shot_model": shot_eval, "seconds": time.perf_counter() - t_run, "n_rallies": n_rallies,
                    "horizon_s": HORIZON_S, "max_future_contacts": MAX_CONTACTS, "K": K})
    fc_dir = demo_forecast(out, seed, cfg, sensor, model, shot_eval)
    summary["learned_forecast"] = str(fc_dir)
    (out / "metrics.json").write_text(json.dumps(summary, indent=1, default=float))
    latest = out.parent / "latest"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(out.name)
    from rogernet.rally import multishot_plots
    multishot_plots.make_all(out)
    _log(f"done in {time.perf_counter() - t_run:.0f}s → {out}")
    return out


def aggregate(ok: list, allres: list, fps: float, out: Path) -> dict:
    n = round(HORIZON_S * fps)
    names = ["learned hybrid", "procedural", "no decision (ball flies on, players stand)"]
    rid = np.array([r["rid"] for r in ok])
    S = {}
    curve_rows, cross_rows = [], []
    for name in names:
        single = np.stack([_single(name, r["methods"][name]["err"]) for r in ok])          # (N, 3, n)
        best = np.stack([_joint_best(r["methods"][name]["err"], n) for r in ok]) if name != names[2] else None
        S[name] = {}
        for j, a in enumerate(AG):
            for h in range(n):
                v = single[:, j, h]
                b = best[:, j, h] if best is not None else np.full(len(v), np.nan)
                curve_rows.append([name, a, f"{(h + 1) / fps:.2f}", f"{np.nanmean(v):.4f}",
                                   f"{np.nanmean(b):.4f}" if best is not None else "", int(np.isfinite(v).sum())])
            for hs in (0.5, 1.0, 2.0, 3.0):
                h = round(hs * fps) - 1
                v = single[:, j, h]
                okv = np.isfinite(v)
                if okv.sum() > 5:
                    S[name].setdefault(a, {})[f"FDE@{hs}"] = cluster_bootstrap_mean(v[okv], rid[okv], 300, 0)
                    if best is not None:
                        bv = best[:, j, h]
                        S[name][a][f"jointbest3_FDE@{hs}"] = cluster_bootstrap_mean(bv[okv], rid[okv], 300, 0)
            crossed = np.stack([r["crossed"] for r in ok])
            for kc, lab in ((0, "0"), (1, "1"), (2, "2"), (3, "3+")):
                mm = (crossed >= 3) if kc == 3 else (crossed == kc)
                vals = single[:, j][mm]
                vals = vals[np.isfinite(vals)]
                if len(vals) > 20:
                    cross_rows.append([name, a, lab, f"{vals.mean():.4f}", len(vals)])
    # reliability horizon: first time the single forecast is no better than the no-decision reference
    rel = {}
    ref = np.stack([r["methods"][names[2]]["err"][0] for r in ok])
    for name in names[:2]:
        single = np.stack([_single(name, r["methods"][name]["err"]) for r in ok])
        rel[name] = {}
        for j, a in enumerate(AG):
            d = np.nanmean(single[:, j], 0) - np.nanmean(ref[:, j], 0)
            worse = np.where(d >= 0)[0]
            rel[name][a] = None if not len(worse) else float((worse[0] + 1) / fps)
    # events: first future contact + point end (single forecast)
    ev_rows, ev = [], {}
    for name in names[:2]:
        dt, dpos, who, missed, false, end_tab = [], [], [], 0, 0, np.zeros((2, 2), int)
        for r in ok:
            m = r["methods"][name]
            cand = range(K) if name == "procedural" else [0]           # procedural: every scenario counts
            tfc = r["true_first_contact"]
            for kk in cand:
                pf = m["first"][kk]
                if tfc and pf:
                    dt.append(pf["t"] - tfc["t"])
                    dpos.append(float(np.linalg.norm(np.array(pf["pos"]) - np.array(tfc["pos"]))))
                    who.append(pf["player"] == tfc["player"])
                    ev_rows.append([name, r["rid"], r["c"], kk, f"{tfc['t']:.3f}", f"{pf['t']:.3f}",
                                    f"{dpos[-1]:.3f}", tfc["player"], pf["player"]])
                elif tfc and not pf:
                    missed += 1
                elif pf and not tfc:
                    false += 1
                pe = m["end"][kk] is not None
                te = r["true_end"] is not None
                end_tab[int(te), int(pe)] += 1
        dt = np.array(dt)
        ev[name] = {"first_contact_pairs": len(dt), "timing_error_s_mean_abs": float(np.abs(dt).mean()) if len(dt) else None,
                    "timing_error_s_median_abs": float(np.median(np.abs(dt))) if len(dt) else None,
                    "location_error_m_median": float(np.median(dpos)) if dpos else None,
                    "hitter_agreement": float(np.mean(who)) if who else None,
                    "missed_true_contact": missed, "predicted_contact_that_did_not_happen": false,
                    "point_end_within_3s_table[true][pred]": end_tab.tolist(),
                    "point_end_accuracy": float(np.trace(end_tab) / max(end_tab.sum(), 1)),
                    "flags_per_candidate_mean": float(np.mean([np.mean(r["methods"][name]["flags"]) for r in ok]))}
    # open-loop vs updated on the chains (time measured from each chain's FIRST cutoff)
    upd_rows = []
    chains: dict[int, list] = {}
    for r in sorted(allres, key=lambda r: (r["rid"], r["c"])):
        chains.setdefault(r["rid"], []).append(r)
    for name in names[:2]:
        ol, up = [[] for _ in range(n)], [[] for _ in range(n)]
        for ch in chains.values():
            if not ch[0]["ok"]:
                continue
            c0 = ch[0]["c"]
            e0 = _single(name, ch[0]["methods"][name]["err"])
            for h in range(n):
                ol[h].append(e0[:, h])
                # newest forecast whose cutoff is BEFORE the scored frame c0 + h + 1 (failed re-forecasts
                # keep the previous forecast in use)
                best = None
                for r in ch:
                    if r["ok"] and r["c"] <= c0 + h:
                        best = r
                lag = c0 + h - best["c"]
                up[h].append(_single(name, best["methods"][name]["err"])[:, lag] if lag < n else np.full(3, np.nan))
        for h in range(n):
            o, u = np.array(ol[h]), np.array(up[h])
            for j, a in enumerate(AG):
                upd_rows.append([name, a, f"{(h + 1) / fps:.2f}", f"{np.nanmean(o[:, j]):.4f}", f"{np.nanmean(u[:, j]):.4f}"])
    _w = lambda p, hdr, rows: _csv(out / "data" / p, hdr, rows)  # noqa: E731
    _w("error_by_horizon.csv", ["method", "agent", "t_s", "single_mean_err_m", "joint_best3_mean_err_m", "n"], curve_rows)
    _w("error_by_contacts_crossed.csv", ["method", "agent", "true_contacts_crossed", "single_mean_err_m", "n_steps"], cross_rows)
    _w("first_contact_pairs.csv", ["method", "rally", "cut", "candidate", "true_t_s", "pred_t_s", "loc_err_m",
                                   "true_hitter", "pred_hitter"], ev_rows)
    _w("open_loop_vs_updated.csv", ["method", "agent", "t_after_first_cutoff_s", "open_loop_mean_err_m",
                                    "updated_mean_err_m"], upd_rows)
    return {"n_forecasts": len(allres), "n_state_estimated": len(ok),
            "not_estimated_reasons": _count([r["note"] for r in allres if not r["ok"]]),
            "fde": S, "events": ev, "unreliable_after_s(single no better than no-decision reference)": rel}


def _count(xs):
    out = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return out


def _csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def demo_forecast(out: Path, seed: int, cfg, sensor, model: SM.ShotModel, shot_eval: dict) -> Path:
    """Learned-hybrid forecast on the SAME demo situation as `rally demo` (declared rule)."""
    from rogernet.rally.experiment import pick_demo
    i, rally, obs, c, est = pick_demo(seed, cfg, sensor, cutoff_after_s=1.6, min_future_contacts=2)
    t0 = float(rally.t[c])
    last = fio.last_observed(obs, c)
    cands = []
    for cid, roll, rule, wgt in learned_candidates(est, cfg, model):
        cand = fio.candidate_from_rollout(cid, roll, rule, last, weight=wgt,
                                          weight_kind=f"shot-model weight of the first predicted shot's mode (test "
                                                      f"ECE {shot_eval['weight_ece']:.3f}; not a calibrated "
                                                      "probability of the whole continuation)")
        if wgt is None:
            cand["weight_kind"] = "unweighted (no predicted contact, so no shot-model weight)"
        cands.append(cand)
    fc = fio.base_forecast(
        scenario_id=f"synthetic-rally{i:03d}-cut{t0:.2f}s", seed=seed, t0=t0,
        observed=fio.observed_block(rally.t, obs, c),
        model={"name": "learned hybrid rollout (shot model K=3 + physics + running model)",
               "kind": "hybrid: learned shot choice; physics flight/bounces; procedural player running",
               "checkpoint": str((out / "checkpoints" / "shot_mdn.npz").relative_to(project_root())),
               "checkpoint_sha256": schema.sha256_of(out / "checkpoints" / "shot_mdn.npz")},
        inputs={"source": "synthetic world (demo stream, never in training)", "world_seed": [seed, 1_000_000 + i],
                "sensor": sensor.as_dict(), "state_estimate": {"note": est.note}},
        quantities=fio.synthetic_quantities(sensor.as_dict(), "learned shot model + physics + running model"),
        candidates=cands,
        display_rule="candidates A, B, C = shot-model modes ranked by model weight at the first predicted contact",
        uncertainty={"note": "each candidate follows the MEAN of one mode; the spread inside a mode is not sampled",
                     "grows_with_horizon": "every later contact is another decision; only the first is branched"},
        limitations=["synthetic only", "later contacts follow the top mode (no further branching)",
                     "volleys, serves, spin, net-cord excluded", "players are ground points (no pose)"],
        horizon={"max_future_contacts": MAX_CONTACTS, "time_limit_s": HORIZON_S})
    d = out / "learned_forecast"
    schema.save_forecast(d / "forecast.json", fc)
    t_end = max(float(cc["t"][-1]) for cc in cands)
    schema.save_truth(d / "truth.json", d / "forecast.json", fio.truth_block(rally, t0, t_end))
    fc, truth = schema.load_pair(d / "forecast.json", d / "truth.json")
    rc = render.RenderConfig()
    (d / "render_config.json").write_text(json.dumps(rc.as_dict(), indent=1))
    render.render_all(fc, d / "figures", rc, truth)
    return d
