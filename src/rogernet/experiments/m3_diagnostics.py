# ------------------------------------------------------------
# m3_diagnostics.py — look INSIDE training: transformer vs GRU vs conditional PINN.
#     python -m rogernet run configs/m3_diagnostics.yaml --seed 0
#
# Steps (outputs in runs/m3_diagnostics/<timestamp>_seed<k>/):
#   1. simulate flights (same generator/splits/sensors as M1), split WHOLE trajectories, cut windows
#   2. reference baselines: constant velocity (K chosen on validation), fitted drag+gravity ODE
#      (drag constant k fitted on TRAINING windows; the PINN's physics loss uses the same k)
#   3. train four networks with the instrumented loop (training/diagnostics.py), several seeds:
#        transformer        learned, no physics                              (brief comparison #1)
#        GRU                learned, no physics, recurrent
#        PINN               conditional PINN: data + prefix + ODE-residual loss (brief comparison #3)
#        PINN_no_physics    the SAME network with the physics weight set to 0 (ablation: is it the
#                           physics loss or just the continuous-time head?)
#      Checkpoint = lowest VALIDATION data loss. Test data is only used for the final scoring.
#   4. diagnostics for the first seed, computed from saved weight snapshots:
#        predictions at 0/25/50/75/100% of training (validation windows)
#        signed PINN residual fields at the same moments (validation windows)
#        2D loss-landscape slices + projected optimisation paths (training subset)
#   5. held-out scoring (test flights: nominal / stress sensor / new lob regime), bootstrap CIs,
#      and every method's disagreement with the drag+gravity equation (finite differences)
#   6. figures via rogernet.plotting.diagnostics_figures (PNG + PDF + caption + data)
# The brief's Hybrid integrator (comparison #2) is not part of this experiment yet.
# ------------------------------------------------------------

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from rogernet import envrecord
from rogernet.config import project_root
from rogernet.data.splits import split_ids
from rogernet.data.synthetic import REGIMES, SensorModel, observe, simulate
from rogernet.data.windows import WindowSpec, make_windows
from rogernet.evaluation import landscape
from rogernet.evaluation.metrics import ade_fde, cluster_bootstrap_mean, curve_with_ci, step_errors
from rogernet.models import baselines as B
from rogernet.models.features import Normalizer, to_metres, to_tensors
from rogernet.models.pinn import (
    ConditionalPINN,
    PhysicsScales,
    PINNLossConfig,
    pinn_terms,
    residual_field,
)
from rogernet.models.rnn import GRUForecaster
from rogernet.models.transformer import TransformerForecaster
from rogernet.physics import BallParams
from rogernet.training.diagnostics import DiagConfig, load_flat, train_diagnosed
from rogernet.training.train import masked_mse, pick_device

FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
G = np.array([0.0, 0.0, -9.81])


def _write_csv(path: Path, header: list[str], rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def plain_terms(model, batch, train):
    """Transformer / GRU: a single data term (the M1 loss)."""
    return {"data": masked_mse(model(batch["x"], batch["mask"]), batch["y"], batch["y_mask"])}


def physics_disagreement(pred: np.ndarray, dt: float, k: float) -> np.ndarray:
    """Per-window RMS of (d²r/dt² − a(dr/dt)) along a predicted path, central differences (m/s²)."""
    v = (pred[:, 2:] - pred[:, :-2]) / (2 * dt)
    a = (pred[:, 2:] - 2 * pred[:, 1:-1] + pred[:, :-2]) / dt**2
    a_phys = G - k * np.linalg.norm(v, axis=-1, keepdims=True) * v
    return np.sqrt((np.linalg.norm(a - a_phys, axis=-1) ** 2).mean(axis=1))


def _nearest(steps: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(steps - target)))


def run(config_path: str, seed: int | None = None, device: str | None = None) -> Path:
    with open(project_root() / config_path) as fh:
        cfg = yaml.safe_load(fh)
    if seed is not None:
        cfg["seed"] = seed
    if device is not None:
        cfg["train"]["device"] = device
        cfg["device_overrides"] = {}
    seed = cfg["seed"]
    rng = np.random.default_rng(seed)
    fps = float(cfg["fps"])
    dt = 1.0 / fps
    params = BallParams()
    spec = WindowSpec(**cfg["window"])
    P, H, _ = spec.steps(fps)
    dg = cfg["diagnostics"]

    run_dir = project_root() / "runs" / cfg["experiment"] / f"{datetime.now():%Y%m%d-%H%M%S}_seed{seed}"
    (run_dir / "data").mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (run_dir / "environment.json").write_text(json.dumps(envrecord.collect(), indent=1))
    _log(f"run folder {run_dir.relative_to(project_root())}")
    t_run = time.perf_counter()

    # ---------------------------------------------------------- 1. data (identical recipe to M1)
    ts = simulate(cfg["data"]["n_trajectories"], REGIMES["groundstroke"], params, rng,
                  fps=fps, min_duration_s=cfg["data"]["min_duration_s"])
    lob = simulate(cfg["data"]["n_regime_test"], REGIMES["lob"], params, rng, fps=fps,
                   min_duration_s=cfg["data"]["min_duration_s"], id_offset=100_000)
    splits = split_ids(ts.ids, rng)
    sensor, stress = SensorModel(**cfg["sensor"]), SensorModel(**cfg["stress_sensor"])
    obs, mask = observe(ts, sensor, rng)
    obs_s, mask_s = observe(ts, stress, rng)
    obs_l, mask_l = observe(lob, sensor, rng)

    def win(t_set, o, m, keep=None):
        return make_windows(t_set.pos, t_set.vel, o, m, t_set.length, t_set.ids, fps, spec, keep_ids=keep)

    W = {k: win(ts, obs, mask, v) for k, v in splits.items()}
    conds = {"nominal": W["test"], "stress": win(ts, obs_s, mask_s, splits["test"]), "regime": win(lob, obs_l, mask_l)}
    (run_dir / "splits.json").write_text(json.dumps({k: v.tolist() for k, v in splits.items()}))
    counts = {k: {"trajectories": len(np.unique(v["traj_id"])), "windows": len(v["traj_id"])}
              for k, v in {**W, **{f"eval_{c}": w for c, w in conds.items()}}.items()}
    _log(f"windows: {counts}")

    # ---------------------------------------------------------- 2. reference baselines
    k_hat = B.fit_drag_k(W["train"], fps, params, n_windows=cfg["baselines"]["drag_fit_windows"], seed=seed)

    def ade_at(pred, w):
        return float(ade_fde(step_errors(pred, w["future_true"]), H - 1)[0].mean())

    best_K = min(cfg["baselines"]["cv_K"], key=lambda K: ade_at(B.constant_velocity(W["val"], K), W["val"]))
    choices = {"k_true_per_m": params.k_per_m, "k_hat_per_m": k_hat, "cv_K": best_K}
    _log(f"baseline choices (validation / training): {choices}")
    preds: dict[str, dict[str, np.ndarray]] = {c: {} for c in conds}
    for c, w in conds.items():
        preds[c]["constant velocity"] = B.constant_velocity(w, best_K)
        preds[c]["fitted physics (drag+gravity)"] = B.fitted_ode(w, fps, params, k_hat)
    _log("baselines done")

    # ---------------------------------------------------------- 3. networks
    norm = Normalizer.fit(W["train"], spec.prefix_s)
    (run_dir / "normalizer.json").write_text(json.dumps(norm.as_dict(), indent=1))
    T = {k: to_tensors(v, norm) for k, v in W.items()}
    Tc = {c: to_tensors(w, norm) for c, w in conds.items()}
    sc = PhysicsScales(tuple(norm.target_scale), tuple(norm.pos_scale), spec.prefix_s, H / fps, k_hat,
                       params.gravity_m_s2)
    pl = cfg["pinn_loss"]
    lc = PINNLossConfig(pl["n_collocation"], pl["eval_grid"])

    def pinn_loss(m, b, train):
        return pinn_terms(m, b, sc, lc, train)

    mc = cfg["models"]
    specs = {  # name: (builder, loss function, loss weights)
        "transformer": (lambda: TransformerForecaster(H, **mc["transformer"]), plain_terms, {"data": 1.0}),
        "GRU": (lambda: GRUForecaster(H, **mc["gru"]), plain_terms, {"data": 1.0}),
        "PINN": (lambda: ConditionalPINN(H, **mc["pinn"]), pinn_loss,
                 {"data": 1.0, "prefix": pl["lambda_prefix"], "physics": pl["lambda_physics"]}),
        "PINN_no_physics": (lambda: ConditionalPINN(H, **mc["pinn"]), pinn_loss,
                            {"data": 1.0, "prefix": pl["lambda_prefix"], "physics": 0.0}),
    }
    (run_dir / "physics_scales.json").write_text(json.dumps({**asdict(sc), **asdict(lc), **pl}, indent=1))
    train_info, models = [], {}
    first = cfg["model_seeds"][0]
    for mname, (build, lfn, wts) in specs.items():
        dev = cfg.get("device_overrides", {}).get(mname, cfg["train"]["device"])
        for ms in cfg["model_seeds"]:
            dcfg = DiagConfig(**{**cfg["train"], "device": dev}, record_modules=(ms == first))
            torch.manual_seed(ms)
            model = build()
            info = train_diagnosed(model, lfn, wts, T["train"], T["val"], dcfg, run_dir, f"{mname}_seed{ms}", ms,
                                   norm.target_scale)
            train_info.append({**info, "model": mname})
            models[(mname, ms)] = model
            device = pick_device(dev)
            model.eval()
            for c in conds:
                with torch.no_grad():
                    out = torch.cat([model(Tc[c]["x"][a:a + 2048].to(device), Tc[c]["mask"][a:a + 2048].to(device))
                                     .cpu() for a in range(0, len(Tc[c]["x"]), 2048)])
                preds[c][f"{mname}|seed{ms}"] = to_metres(out, Tc[c]["anchor"], norm)
            _log(f"trained {mname} seed {ms} on {info['device']}: best val data loss {info['best_val_data_loss']:.4f}"
                 f" at epoch {info['best_epoch']} ({info['seconds']:.0f}s, {info['steps']} steps, "
                 f"{info['params']} params)")
    (run_dir / "training_summary.json").write_text(json.dumps(train_info, indent=1))

    # ---------------------------------------------------------- 4. diagnostics from snapshots (first seed)
    vw = W["val"]
    rng_d = np.random.default_rng(seed + 11)
    prog_idx = np.sort(rng_d.choice(len(vw["traj_id"]), size=min(dg["progress_windows"], len(vw["traj_id"])),
                                    replace=False))
    one_per_traj: dict[int, int] = {}
    for i in np.argsort(np.abs(vw["t0"] - dg["residual_t0_s"])):
        one_per_traj.setdefault(int(vw["traj_id"][i]), int(i))
    speed = np.linalg.norm(vw["state_t0"][:, 3:], axis=1)          # validation truth, used only to SORT rows
    cand = sorted(one_per_traj.values(), key=lambda i: speed[i])
    res_idx = [cand[int(i)] for i in np.linspace(0, len(cand) - 1, min(dg["residual_windows"], len(cand)))]
    ex_idx = [res_idx[round(q * (len(res_idx) - 1))] for q in (0.2, 0.5, 0.85)]  # slow / middle / fast
    tv = T["val"]
    tau_min = float(-(P - 1) * dt / sc.horizon_s)
    tau_grid = torch.linspace(tau_min, 1.0, dg["residual_grid"])

    def sub(t, idx):
        return {k: v[torch.as_tensor(np.asarray(idx))] for k, v in t.items()}

    prog, ex_rows, prog_rows, res_store, fracs_used = sub(tv, prog_idx), [], [], {}, []
    exs = sub(tv, ex_idx)
    for e, i in enumerate(ex_idx):  # observed prefix + truth for the example windows
        for j in range(P):
            o = vw["prefix_obs"][i, j]
            ex_rows.append(["observed prefix", "", "", "", e, i, f"{vw['prefix_t'][i, j]:.3f}", int(vw["prefix_mask"][i, j]),
                            *(("" if np.isnan(v) else f"{v:.4f}") for v in o)])
        for j in range(H):
            ex_rows.append(["future truth", "", "", "", e, i, f"{vw['future_t'][i, j]:.3f}", 1,
                            *(f"{v:.4f}" for v in vw["future_true"][i, j])])
    for mname, (build, _lfn, _w) in specs.items():
        snap = np.load(run_dir / "checkpoints" / f"{mname}_seed{first}_snapshots.npz")
        steps = snap["steps"]
        steps_run = int(steps[-1])
        m = build()                                              # CPU copy for analysis
        m.eval()
        for f in FRACTIONS:
            k = _nearest(steps, f * steps_run)
            load_flat(m, torch.tensor(snap["theta"][k]))
            fracs_used.append([mname, f, int(steps[k]), steps_run])
            with torch.no_grad():
                pm = to_metres(m(prog["x"], prog["mask"]), prog["anchor"], norm)
                pe = to_metres(m(exs["x"], exs["mask"]), exs["anchor"], norm)
            err = step_errors(pm, vw["future_true"][prog_idx])
            prog_rows.append([mname, f, int(steps[k]), f"{err.mean():.5f}", f"{err[:, -1].mean():.5f}", len(prog_idx)])
            for e, i in enumerate(ex_idx):
                for j in range(H):
                    ex_rows.append([f"{mname} forecast", mname, f, int(steps[k]), e, i,
                                    f"{vw['future_t'][i, j]:.3f}", 1, *(f"{v:.4f}" for v in pe[e, j])])
            if isinstance(m, ConditionalPINN):
                rs = sub(tv, res_idx)
                rf = residual_field(m, rs["x"], rs["mask"], tau_grid, sc)
                res_store.setdefault(mname, []).append({k2: v.numpy() for k2, v in rf.items()})
                ef = residual_field(m, exs["x"], exs["mask"], tau_grid, sc)   # continuous curve for examples
                pos = ef["pos_rel_m"].numpy() + exs["anchor"].numpy()[:, None]
                for e, i in enumerate(ex_idx):
                    for q in range(len(tau_grid)):
                        ex_rows.append([f"{mname} continuous curve", mname, f, int(steps[k]), e, i,
                                        f"{float(tau_grid[q]) * sc.horizon_s:.4f}", 1,
                                        *(f"{v:.4f}" for v in pos[e, q])])
    hdr = ["series", "model", "fraction", "step", "example", "val_window", "t_rel_s", "visible", "x", "y", "z"]
    _write_csv(run_dir / "data" / "progress_examples.csv", hdr, ex_rows)
    _write_csv(run_dir / "data" / "progress_ade.csv", ["model", "fraction", "step", "ADE_m", "FDE_m", "n_windows"],
               prog_rows)
    _write_csv(run_dir / "data" / "snapshot_fractions.csv", ["model", "fraction", "step_used", "steps_run"], fracs_used)
    res_rows = []
    for mname, lst in res_store.items():
        arr = {k2: np.stack([d[k2] for d in lst]) for k2 in lst[0]}      # (F, N, Q, 3)
        np.savez_compressed(run_dir / "data" / f"residuals_{mname}.npz", t_s=tau_grid.numpy() * sc.horizon_s,
                            fractions=np.asarray(FRACTIONS), val_window=np.asarray(res_idx),
                            speed_t0_m_s=speed[res_idx], **arr)
        for fi, f in enumerate(FRACTIONS):
            for r, i in enumerate(res_idx):
                for q in range(len(tau_grid)):
                    res_rows.append([mname, f, r, i, f"{speed[i]:.3f}", f"{float(tau_grid[q]) * sc.horizon_s:.4f}",
                                     *(f"{v:.5g}" for v in arr["res_r_m_s"][fi, r, q]),
                                     *(f"{v:.5g}" for v in arr["res_v_m_s2"][fi, r, q])])
    _write_csv(run_dir / "data" / "pinn_residuals.csv",
               ["model", "fraction", "row", "val_window", "speed_t0_m_s", "t_rel_s", "res_r_x_m_s", "res_r_y_m_s",
                "res_r_z_m_s", "res_v_x_m_s2", "res_v_y_m_s2", "res_v_z_m_s2"], res_rows)
    _log("progress + residual diagnostics done")

    # loss landscapes (training subset, CPU float32, deterministic collocation grid)
    lidx = np.sort(np.random.default_rng(seed + 13).choice(len(T["train"]["x"]), dg["landscape_windows"],
                                                           replace=False))
    lsub = sub(T["train"], lidx)
    alphas = np.linspace(*dg["alpha_range"], dg["landscape_grid"])
    betas = np.linspace(*dg["beta_range"], dg["landscape_grid"])
    land_info = {}
    for mname, (build, lfn, wts) in specs.items():
        snap = np.load(run_dir / "checkpoints" / f"{mname}_seed{first}_snapshots.npz")
        m = build()
        m.eval()

        def loss_at(m=m, lfn=lfn, wts=wts):
            with torch.no_grad():
                L = {k2: float(v) for k2, v in lfn(m, lsub, False).items()}
            return {"total": sum(wts[k2] * L[k2] for k2 in wts), **L}

        theta = snap["theta"]
        centre = theta[-1].astype(np.float64)
        d1, d2, info = landscape.directions(m, theta[0], theta[-1], seed=dg["landscape_seed"])
        surf = landscape.grid(m, loss_at, centre, d1, d2, alphas, betas)
        proj = landscape.project(theta, centre, d1, d2)
        path_loss = []
        for th in theta:
            load_flat(m, torch.tensor(th))
            path_loss.append(loss_at())
        best = torch.load(run_dir / "checkpoints" / f"{mname}_seed{first}.pt", map_location="cpu")
        m.load_state_dict(best)
        best_vec = torch.cat([p.detach().reshape(-1) for p in m.parameters()]).numpy()
        bproj = landscape.project(best_vec[None], centre, d1, d2)[0]
        best_loss = loss_at()
        np.savez_compressed(run_dir / "data" / f"landscape_{mname}.npz", alphas=alphas, betas=betas,
                            d1=d1.astype(np.float32), d2=d2.astype(np.float32), train_subset=lidx,
                            **{f"surface_{k2}": v for k2, v in surf.items()})
        keys = list(path_loss[0])
        rows = [[int(s), f"{a:.6f}", f"{b:.6f}", f"{o:.4f}", *(f"{pl_[k2]:.6g}" for k2 in keys)]
                for s, (a, b, o), pl_ in zip(snap["steps"], proj, path_loss, strict=True)]
        rows.append(["best_checkpoint", f"{bproj[0]:.6f}", f"{bproj[1]:.6f}", f"{bproj[2]:.4f}",
                     *(f"{best_loss[k2]:.6g}" for k2 in keys)])
        _write_csv(run_dir / "data" / f"landscape_path_{mname}.csv",
                   ["step", "alpha", "beta", "off_plane_fraction", *[f"loss_{k2}" for k2 in keys]], rows)
        land_info[mname] = {**info, "loss_weights": wts, "n_train_windows": len(lidx),
                            "alpha_range": list(dg["alpha_range"]), "beta_range": list(dg["beta_range"]),
                            "grid": dg["landscape_grid"]}
        _log(f"landscape {mname} done")
    (run_dir / "data" / "landscape_info.json").write_text(json.dumps(land_info, indent=1))

    # ---------------------------------------------------------- 5. held-out scoring
    metric_rows, curve_rows, phys_rows, summary = [], [], [], {}
    for c, w in conds.items():
        np.savez_compressed(run_dir / "data" / f"predictions_{c}.npz", truth=w["future_true"], traj_id=w["traj_id"],
                            **{k.replace("|", "__"): v for k, v in preds[c].items()})
        for meth, pred in preds[c].items():
            err = step_errors(pred, w["future_true"])
            base, sd = (meth.split("|seed") + [""])[:2]
            for hs in cfg["report_horizons_s"]:
                a, f = ade_fde(err, round(hs * fps) - 1)
                am, alo, ahi = cluster_bootstrap_mean(a, w["traj_id"], cfg["bootstrap"], seed)
                fm, flo, fhi = cluster_bootstrap_mean(f, w["traj_id"], cfg["bootstrap"], seed)
                metric_rows.append([c, base, sd, hs, f"{am:.5f}", f"{alo:.5f}", f"{ahi:.5f}", f"{fm:.5f}",
                                    f"{flo:.5f}", f"{fhi:.5f}", len(a), len(np.unique(w["traj_id"]))])
                summary.setdefault(c, {}).setdefault(base, {}).setdefault(f"ADE@{hs}", []).append(am)
                summary[c][base].setdefault(f"FDE@{hs}", []).append(fm)
            cur = curve_with_ci(err, w["traj_id"], n_boot=300, seed=seed)
            for h in range(H):
                curve_rows.append([c, base, sd, f"{(h + 1) / fps:.3f}", *(f"{v:.5f}" for v in cur[h])])
            pd_ = physics_disagreement(pred, dt, k_hat)
            pm, plo, phi = cluster_bootstrap_mean(pd_, w["traj_id"], cfg["bootstrap"], seed)
            phys_rows.append([c, base, sd, f"{pm:.5f}", f"{plo:.5f}", f"{phi:.5f}", len(pd_)])
    _write_csv(run_dir / "data" / "metrics.csv",
               ["condition", "method", "seed", "horizon_s", "ADE_m", "ADE_lo", "ADE_hi", "FDE_m", "FDE_lo", "FDE_hi",
                "n_windows", "n_trajectories"], metric_rows)
    _write_csv(run_dir / "data" / "error_by_horizon.csv",
               ["condition", "method", "seed", "t_s", "mean_err_m", "ci_lo", "ci_hi"], curve_rows)
    _write_csv(run_dir / "data" / "physics_disagreement.csv",
               ["condition", "method", "seed", "rms_m_s2", "ci_lo", "ci_hi", "n_windows"], phys_rows)

    agg = {c: {m: {k: {"mean_over_seeds": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)),
                       "n_seeds": len(v)} for k, v in d.items()} for m, d in dm.items()} for c, dm in summary.items()}
    result = {"seed": seed, "counts": counts, "baseline_choices": choices, "ball_params": params.as_dict(),
              "sensor": asdict(sensor), "stress_sensor": asdict(stress), "window": asdict(spec), "metrics": agg,
              "seconds": time.perf_counter() - t_run}
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=1))
    latest = run_dir.parent / "latest"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(run_dir.name)
    from rogernet.plotting import diagnostics_figures
    diagnostics_figures.make_all(run_dir)
    _log(f"done in {time.perf_counter() - t_run:.0f}s -> {run_dir.relative_to(project_root())}")
    return run_dir
