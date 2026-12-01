# ------------------------------------------------------------
# m1_synthetic.py — Phase 1 experiment, end to end, from ONE command:
#     python -m rogernet run configs/m1_synthetic.yaml --seed 0
#
# Steps (each output lands in runs/m1_synthetic/<timestamp>_seed<k>/):
#   1. simulate flights, split WHOLE trajectories train/val/test, then cut windows
#   2. build 3 evaluation conditions:
#        nominal  = test flights, same sensor as training
#        stress   = same test flights, noisier sensor with many more missed frames
#        regime   = NEW kind of flight (steep slow lobs) never seen in training
#   3. baselines (settings chosen on validation), drag constant fitted on training
#   4. GRU + transformer, several seeds, checkpoint chosen on validation loss
#   5. score everything against the exact simulated truth (ADE/FDE, bootstrap CIs)
#   6. extra evidence: input-removal test + attention weights, example windows,
#      signed-error table, two-knob loss-surface teaching fit
#   7. figures (PNG+PDF+caption+CSV) via rogernet.plotting.m1_figures
# ------------------------------------------------------------

from __future__ import annotations

import csv
import json
import os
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
from rogernet.evaluation.metrics import ade_fde, cluster_bootstrap_mean, curve_with_ci, step_errors
from rogernet.models import baselines as B
from rogernet.models.features import Normalizer, to_tensors
from rogernet.models.rnn import GRUForecaster
from rogernet.models.transformer import TransformerForecaster
from rogernet.physics import BallParams
from rogernet.teaching import two_knob
from rogernet.training.train import TrainConfig, pick_device, predict_metres, train_model


def _write_csv(path: Path, header: list[str], rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def run(config_path: str, seed: int | None = None, device: str | None = None, backend: str | None = None) -> Path:
    with open(project_root() / config_path) as fh:
        cfg = yaml.safe_load(fh)
    if seed is not None:
        cfg["seed"] = seed
    if device is not None:
        cfg["train"]["device"] = device
    if backend is not None:
        cfg["train"]["backend"] = backend
    seed = cfg["seed"]
    rng = np.random.default_rng(seed)
    fps = float(cfg["fps"])
    params = BallParams()
    spec = WindowSpec(**cfg["window"])
    P, H, _ = spec.steps(fps)

    run_dir = project_root() / "runs" / cfg["experiment"] / f"{datetime.now():%Y%m%d-%H%M%S}_seed{seed}"
    (run_dir / "data").mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))  # the config ACTUALLY used
    (run_dir / "environment.json").write_text(json.dumps(envrecord.collect(), indent=1))
    _log(f"run folder {run_dir.relative_to(project_root())}")
    t_run = time.perf_counter()

    # ---------------------------------------------------------- 1. data
    ts = simulate(cfg["data"]["n_trajectories"], REGIMES["groundstroke"], params, rng,
                  fps=fps, min_duration_s=cfg["data"]["min_duration_s"])
    lob = simulate(cfg["data"]["n_regime_test"], REGIMES["lob"], params, rng, fps=fps,
                   min_duration_s=cfg["data"]["min_duration_s"], id_offset=100_000)
    splits = split_ids(ts.ids, rng)
    sensor, stress = SensorModel(**cfg["sensor"]), SensorModel(**cfg["stress_sensor"])
    obs, mask = observe(ts, sensor, rng)
    obs_s, mask_s = observe(ts, stress, rng)        # same flights, harder sensor
    obs_l, mask_l = observe(lob, sensor, rng)

    def win(t_set, o, m, keep=None):
        return make_windows(t_set.pos, t_set.vel, o, m, t_set.length, t_set.ids, fps, spec, keep_ids=keep)

    W = {k: win(ts, obs, mask, v) for k, v in splits.items()}
    conds = {"nominal": W["test"], "stress": win(ts, obs_s, mask_s, splits["test"]),
             "regime": win(lob, obs_l, mask_l)}
    (run_dir / "splits.json").write_text(json.dumps({k: v.tolist() for k, v in splits.items()}))
    counts = {k: {"trajectories": len(np.unique(v["traj_id"])), "windows": len(v["traj_id"])}
              for k, v in {**W, **{f"eval_{c}": w for c, w in conds.items()}}.items()}
    _log(f"windows: {counts}")

    # flights for the court/3D figure (clean truth; first 30 train + 10 lob)
    rows = []
    for src, tset, ids in (("train", ts, splits["train"][:30]), ("lob", lob, lob.ids[:10])):
        for tid in ids:
            n = int(np.where(tset.ids == tid)[0][0])
            for i in range(tset.length[n]):
                rows.append([src, int(tid), f"{i / fps:.3f}", *(f"{v:.4f}" for v in tset.pos[n, i])])
    _write_csv(run_dir / "data" / "trajectories_sample.csv", ["set", "traj_id", "t_s", "x", "y", "z"], rows)

    # ---------------------------------------------------------- 2. baselines (tuned on validation)
    def ade_at(pred, w, h=H - 1):
        return float(ade_fde(step_errors(pred, w["future_true"]), h)[0].mean())

    k_hat = B.fit_drag_k(W["train"], fps, params, n_windows=cfg["baselines"]["drag_fit_windows"], seed=seed)
    best_K = min(cfg["baselines"]["cv_K"], key=lambda K: ade_at(B.constant_velocity(W["val"], K), W["val"]))
    best_qr = min(((q, r) for q in cfg["baselines"]["kalman_q"] for r in cfg["baselines"]["kalman_r"]),
                  key=lambda qr: ade_at(B.kalman_gravity(W["val"], fps, *qr), W["val"]))
    choices = {"k_true_per_m": params.k_per_m, "k_hat_per_m": k_hat, "cv_K": best_K,
               "kalman_q": best_qr[0], "kalman_r": best_qr[1]}
    _log(f"baseline choices (validation): {choices}")

    preds: dict[str, dict[str, np.ndarray]] = {c: {} for c in conds}
    for c, w in conds.items():
        preds[c]["last position"] = B.last_position(w, H)
        preds[c]["constant velocity"] = B.constant_velocity(w, best_K)
        preds[c]["Kalman (gravity, no drag)"] = B.kalman_gravity(w, fps, *best_qr)
        preds[c]["fitted physics (drag+gravity)"] = B.fitted_ode(w, fps, params, k_hat)
        preds[c]["ORACLE true state+physics"] = B.oracle(w, fps, params)
    _log("baselines done")

    # ---------------------------------------------------------- 3. neural models
    norm = Normalizer.fit(W["train"], spec.prefix_s)
    (run_dir / "normalizer.json").write_text(json.dumps(norm.as_dict(), indent=1))
    T = {k: to_tensors(v, norm) for k, v in W.items()}
    Tc = {c: to_tensors(w, norm) for c, w in conds.items()}
    tcfg = TrainConfig(**cfg["train"])
    if tcfg.backend == "mlx":
        # must be decided BEFORE mlx is imported (precision of float32 matmuls on M5 GPUs)
        os.environ["MLX_ENABLE_TF32"] = "1" if tcfg.mlx_tf32 else "0"
        import mlx.core as mx

        from rogernet.training import train_mlx

        def build(kind: str, ms: int):
            mx.random.seed(ms)
            return train_mlx.BUILDERS[kind](H, **cfg["models"][kind.lower()])

        trainer = train_mlx.train_model

        def predict(model, t):
            return train_mlx.predict_metres(model, t, norm)

        def attention(model, t):
            return model.attention_weights(mx.array(t["x"].numpy()), mx.array(t["mask"].numpy()))
    elif tcfg.backend == "torch":
        device = pick_device(tcfg.device)
        torch_models = {"GRU": GRUForecaster, "transformer": TransformerForecaster}

        def build(kind: str, ms: int):
            torch.manual_seed(ms)
            return torch_models[kind](H, **cfg["models"][kind.lower()])

        trainer = train_model

        def predict(model, t):
            return predict_metres(model, t, norm, device)

        def attention(model, t):
            with torch.no_grad():
                return [a.cpu().numpy() for a in model.attention_weights(t["x"].to(device), t["mask"].to(device))]
    else:
        raise ValueError(f"unknown train.backend {tcfg.backend!r} (use 'torch' or 'mlx')")
    _log(f"neural backend: {tcfg.backend}" + (f" (MLX_ENABLE_TF32={os.environ['MLX_ENABLE_TF32']})"
                                             if tcfg.backend == "mlx" else f" on {tcfg.device}"))
    train_info, models = [], {}
    for mname in ("GRU", "transformer"):
        for ms in cfg["model_seeds"]:
            model = build(mname, ms)
            info = trainer(model, T["train"], T["val"], tcfg, run_dir, f"{mname}_seed{ms}", ms)
            train_info.append(info)
            models[(mname, ms)] = model
            for c in conds:
                preds[c][f"{mname}|seed{ms}"] = predict(model, Tc[c])
            _log(f"trained {mname} seed {ms}: best val {info['best_val_loss']:.4f} at epoch "
                 f"{info['best_epoch']} ({info['seconds']:.0f}s, {info['params']} params)")
    (run_dir / "training_summary.json").write_text(json.dumps(train_info, indent=1))

    # ---------------------------------------------------------- 4. scoring
    metric_rows, curve_rows, summary = [], [], {}
    for c, w in conds.items():
        np.savez_compressed(run_dir / "data" / f"predictions_{c}.npz", truth=w["future_true"],
                            traj_id=w["traj_id"], **{k.replace("|", "__"): v for k, v in preds[c].items()})
        for meth, pred in preds[c].items():
            err = step_errors(pred, w["future_true"])
            base, sd = (meth.split("|seed") + [""])[:2]
            for hs in cfg["report_horizons_s"]:
                hi = round(hs * fps) - 1
                a, f = ade_fde(err, hi)
                am, alo, ahi = cluster_bootstrap_mean(a, w["traj_id"], cfg["bootstrap"], seed)
                fm, flo, fhi = cluster_bootstrap_mean(f, w["traj_id"], cfg["bootstrap"], seed)
                metric_rows.append([c, base, sd, hs, f"{am:.5f}", f"{alo:.5f}", f"{ahi:.5f}", f"{fm:.5f}",
                                    f"{flo:.5f}", f"{fhi:.5f}", len(a), len(np.unique(w["traj_id"]))])
                summary.setdefault(c, {}).setdefault(base, {}).setdefault(f"ADE@{hs}", []).append(am)
                summary[c][base].setdefault(f"FDE@{hs}", []).append(fm)
            cur = curve_with_ci(err, w["traj_id"], n_boot=300, seed=seed)
            for h in range(H):
                curve_rows.append([c, base, sd, f"{(h + 1) / fps:.3f}", *(f"{v:.5f}" for v in cur[h])])
    _write_csv(run_dir / "data" / "metrics.csv",
               ["condition", "method", "seed", "horizon_s", "ADE_m", "ADE_lo", "ADE_hi", "FDE_m", "FDE_lo",
                "FDE_hi", "n_windows", "n_trajectories"], metric_rows)
    _write_csv(run_dir / "data" / "error_by_horizon.csv",
               ["condition", "method", "seed", "t_s", "mean_err_m", "ci_lo", "ci_hi"], curve_rows)

    # ---------------------------------------------------------- 5. extra evidence
    tr0 = models[("transformer", cfg["model_seeds"][0])]
    # (a) input-removal: hide the most recent vs the oldest 0.1 s of the prefix
    removal = []
    drop = round(0.1 * fps)
    for label, sl in (("nothing hidden", None), ("hide oldest 0.1 s", slice(0, drop)),
                      ("hide newest 0.1 s", slice(P - drop, P))):
        w = {k: v.copy() for k, v in conds["nominal"].items()}
        if sl is not None:
            w["prefix_mask"][:, sl] = False
            w["prefix_obs"][:, sl] = np.nan
        ok = w["prefix_mask"].sum(1) >= 1
        w = {k: v[ok] for k, v in w.items()}
        pr = predict(tr0, to_tensors(w, norm))
        a, _ = ade_fde(step_errors(pr, w["future_true"]), H - 1)
        m, lo, hi = cluster_bootstrap_mean(a, w["traj_id"], cfg["bootstrap"], seed)
        removal.append([label, f"{m:.5f}", f"{lo:.5f}", f"{hi:.5f}", int(ok.sum())])
    _write_csv(run_dir / "data" / "input_removal.csv", ["condition", "ADE05_m", "lo", "hi", "n_windows"], removal)
    # (b) attention of [CLS] to each prefix frame, per layer (head-averaged), nominal test
    tt = Tc["nominal"]
    att_rows = []
    att = attention(tr0, tt)                                         # list of (W, heads, 1+P, 1+P) numpy
    for li, a in enumerate(att):
        cls_to_frames = a[:, :, 0, 1:].mean(1)                       # (W, P)
        for j in range(P):
            att_rows.append([li, f"{(j - P + 1) / fps:.3f}", f"{cls_to_frames[:, j].mean():.6f}",
                             f"{np.percentile(cls_to_frames[:, j], 25):.6f}",
                             f"{np.percentile(cls_to_frames[:, j], 75):.6f}"])
    _write_csv(run_dir / "data" / "attention_cls.csv", ["layer", "t_rel_s", "mean", "q25", "q75"], att_rows)

    # (c) example windows for the timeline figure: one ordinary, one with a gap right before t0
    wn = conds["nominal"]
    rng_ex = np.random.default_rng(seed + 7)
    gap = np.where(~wn["prefix_mask"][:, -2:].all(axis=1))[0]
    ex = [int(rng_ex.integers(len(wn["traj_id"]))), int(gap[0]) if len(gap) else 1]
    ex_rows = []
    for e in ex:
        for i in range(P):
            o = wn["prefix_obs"][e, i]
            ex_rows.append([e, "observed prefix", f"{wn['prefix_t'][e, i]:.3f}", int(wn["prefix_mask"][e, i]),
                            *(("" if np.isnan(v) else f"{v:.4f}") for v in o)])
        for i in range(H):
            ex_rows.append([e, "future truth (revealed later)", f"{wn['future_t'][e, i]:.3f}", 1,
                            *(f"{v:.4f}" for v in wn["future_true"][e, i])])
            for meth in ("constant velocity", "Kalman (gravity, no drag)", "fitted physics (drag+gravity)",
                         f"GRU|seed{cfg['model_seeds'][0]}", f"transformer|seed{cfg['model_seeds'][0]}"):
                ex_rows.append([e, meth.split("|")[0], f"{wn['future_t'][e, i]:.3f}", 1,
                                *(f"{v:.4f}" for v in preds["nominal"][meth][e, i])])
    _write_csv(run_dir / "data" / "example_windows.csv", ["window", "series", "t_rel_s", "visible", "x", "y", "z"],
               ex_rows)

    # (d) signed vertical errors: one window per test flight (cutoff nearest 0.45 s), sorted by speed
    sel = {}
    for idx in np.argsort(np.abs(wn["t0"] - 0.45)):
        sel.setdefault(int(wn["traj_id"][idx]), int(idx))
    by_speed = sorted(sel.values(), key=lambda i: np.linalg.norm(wn["state_t0"][i, 3:]))
    # 60 flights spread evenly over the whole speed range (not just the slowest 60)
    pick = [by_speed[int(i)] for i in np.linspace(0, len(by_speed) - 1, min(60, len(by_speed)))]
    sg_rows = []
    for meth in ("constant velocity", f"transformer|seed{cfg['model_seeds'][0]}", "fitted physics (drag+gravity)"):
        d = preds["nominal"][meth][pick] - wn["future_true"][pick]
        for r, i in enumerate(pick):
            spd = float(np.linalg.norm(wn["state_t0"][i, 3:]))
            for h in range(H):
                sg_rows.append([meth.split("|")[0], r, i, f"{spd:.2f}", f"{(h + 1) / fps:.3f}", f"{d[r, h, 2]:.5f}",
                                f"{np.linalg.norm(d[r, h]):.5f}"])
    _write_csv(run_dir / "data" / "signed_errors.csv",
               ["method", "row", "window", "speed_at_t0_m_s", "t_s", "z_error_m", "abs_error_m"], sg_rows)

    # ---------------------------------------------------------- 6. teaching fit (two knobs)
    tk = two_knob.run(run_dir / "teaching")
    _log("teaching fit done")

    # ---------------------------------------------------------- 7. summary + figures
    agg = {c: {m: {k: {"mean_over_seeds": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)),
                       "n_seeds": len(v)} for k, v in d.items()} for m, d in dm.items()} for c, dm in summary.items()}
    result = {"seed": seed, "counts": counts, "baseline_choices": choices, "ball_params": params.as_dict(),
              "sensor": asdict(sensor), "stress_sensor": asdict(stress), "window": asdict(spec),
              "metrics": agg, "input_removal": removal, "teaching": tk["prefixes"],
              "seconds": time.perf_counter() - t_run}
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=1))
    latest = run_dir.parent / "latest"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(run_dir.name)
    from rogernet.plotting import m1_figures
    m1_figures.make_all(run_dir)
    _log(f"done in {time.perf_counter() - t_run:.0f}s -> {run_dir.relative_to(project_root())}")
    return run_dir
