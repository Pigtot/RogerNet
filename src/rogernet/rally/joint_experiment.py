# ------------------------------------------------------------
# joint_experiment.py — milestone R3, end to end from ONE command:
#     python -m rogernet rally train configs/rally_joint.yaml --seed 0
#
#   1. simulate rallies (all CPU cores), split WHOLE rallies, cut causal windows
#   2. time the same training step on MLX (GPU) vs PyTorch MPS vs PyTorch CPU
#   3. train: joint transformer K=3 and K=1 (MLX), GRU K=1 (PyTorch CPU); validation checkpoints
#   4. evaluate on the test rallies with PyTorch on MPS (MLX weights loaded; parity recorded):
#      per-agent errors by horizon, joint best-of-3 (same index), NLL, calibration,
#      before-contact vs contact-crossing, consistency flags, input-removal (interaction) test;
#      constant velocity + procedural baselines
#   5. a saved learned forecast (forecast.json → truth.json) on the demo situation + figures
#   6. evaluation figures + report.pdf
# Output: runs/rally_joint/<time>_seed<N>/ (+ `latest` symlink)
# ------------------------------------------------------------

from __future__ import annotations

import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from rogernet import envrecord
from rogernet.config import project_root
from rogernet.rally import baselines, eval_plots, render, schema
from rogernet.rally import evaluate as ev
from rogernet.rally import features as F
from rogernet.rally import forecast_io as fio
from rogernet.rally.consistency import check_candidate
from rogernet.rally.dataset import AGENTS, JointWindowSpec, make_windows, simulate_many, split_rallies
from rogernet.rally.sensor import RallySensor
from rogernet.rally.train import JointTrainConfig, train_mlx, train_torch
from rogernet.rally.world import WorldConfig


def _log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def _csv(path: Path, header, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(header)
        wr.writerows(rows)


# ---------------------------------------------------------------- model construction


def build(spec: dict, P: int, H: int, backend: str):
    if spec["arch"] == "transformer":
        kw = {k: spec[k] for k in ("K", "d", "heads", "layers", "ff")}
        if backend == "mlx":
            from rogernet.rally.nets_mlx import JointTransformer
            return JointTransformer(P, H, **kw)
        from rogernet.rally.nets_torch import JointTransformer
        return JointTransformer(P, H, **kw)
    from rogernet.rally.nets_torch import GRUJoint
    return GRUJoint(P, H, K=spec["K"], hidden=spec["hidden"], layers=spec["layers"])


def torch_predict(model, x: np.ndarray, device: str = "mps", bs: int = 4096):
    import torch
    dev = torch.device(device if torch.backends.mps.is_available() or device == "cpu" else "cpu")
    model.to(dev).eval()
    outs = [[], [], []]
    with torch.no_grad():
        for s in range(0, len(x), bs):
            r = model(torch.tensor(x[s:s + bs], device=dev))
            for o, v in zip(outs, r, strict=True):
                o.append(v.float().cpu().numpy())
    mu, logsig, logits = (np.concatenate(o) for o in outs)
    wts = np.exp(logits - logits.max(1, keepdims=True))
    return mu, logsig, wts / wts.sum(1, keepdims=True)


def to_metric(mu, logsig, an, norm):
    pred = F.to_metres(mu.astype(np.float64), an, norm)
    sig = {k: np.exp(logsig[..., j].astype(np.float64)) * norm.scale[k] for j, k in enumerate(AGENTS)}
    return pred, sig


# ---------------------------------------------------------------- backend timing


def time_backends(spec: dict, data: dict, P: int, H: int, tcfg: JointTrainConfig, steps: int, out: Path) -> dict:
    """Same transformer, same batches, same loss: examples/second for each backend on this Mac."""
    res = {}
    tmp = out / "backend_timing"
    (tmp / "checkpoints").mkdir(parents=True, exist_ok=True)
    small = {s: {k: v[: steps * tcfg.batch_size] for k, v in data[s].items()} for s in ("train",)}
    small["val"] = {k: v[:512] for k, v in data["val"].items()}
    for name, backend, device in (("MLX (GPU)", "mlx", None), ("PyTorch MPS (GPU)", "torch", "mps"),
                                  ("PyTorch CPU", "torch", "cpu")):
        cfg = JointTrainConfig(**{**tcfg.__dict__, "epochs": 2, "backend": backend, "device": device or "mps",
                                  "max_steps_per_epoch": steps, "patience": 99})
        model = build(spec, P, H, backend)
        tag = f"timing_{backend}_{device}"
        info = (train_mlx if backend == "mlx" else train_torch)(model, small, cfg, tmp, tag, 0)
        with open(tmp / "logs" / f"{tag}_epochs.csv") as fh:
            sec = [float(r["seconds"]) for r in csv.DictReader(fh)]
        steady = steps * cfg.batch_size / max(sec[1] - sec[0], 1e-9)   # epoch 2: compiled + warmed up
        res[name] = {"examples_per_s_steady": steady, "examples_per_s_including_first_epoch_compile": info["examples_per_s"],
                     "steps_per_epoch": steps, "batch_size": cfg.batch_size}
        _log(f"  backend timing {name}: {steady:.0f} examples/s (steady state)")
    return res


# ---------------------------------------------------------------- the run


def run(config_path: str, seed: int | None = None, quick: bool = False) -> Path:
    cfg = yaml.safe_load((project_root() / config_path).read_text())
    if seed is not None:
        cfg["seed"] = seed
    if quick:                                   # smoke test of the whole pipeline (not results)
        cfg["n_rallies"], cfg["train"]["epochs"], cfg["procedural_eval_windows"] = 120, 2, 60
        cfg["backend_timing_steps"] = 5
    seed = cfg["seed"]
    spec = JointWindowSpec(**cfg["window"])
    P, H, _ = spec.steps()
    fps = spec.fps
    world, sensor = WorldConfig(), RallySensor()
    out = project_root() / "runs" / (cfg["experiment"] + ("_quick" if quick else "")) / \
        f"{datetime.now():%Y%m%d-%H%M%S}_seed{seed}"
    for sub in ("data", "logs", "checkpoints", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out / "environment.json").write_text(json.dumps(envrecord.collect(), indent=1))
    t_run = time.perf_counter()

    # ---- 1. data
    _log(f"simulating {cfg['n_rallies']} rallies on all CPU cores")
    rallies = simulate_many(cfg["n_rallies"], seed, world, sensor)
    splits = split_rallies(len(rallies), np.random.default_rng([seed, 7]))
    (out / "splits.json").write_text(json.dumps({k: v.tolist() for k, v in splits.items()}))
    W = {s: make_windows(rallies, ids, spec, cfg["report_horizons_s"]) for s, ids in splits.items()}
    n_contacts = [sum(e["type"] == "contact" for e in r.events) for r, _ in rallies]
    ends = {}
    for r, _ in rallies:
        ends[r.end_reason] = ends.get(r.end_reason, 0) + 1
    counts = {s: {"rallies": int(len(splits[s])), "windows": int(len(W[s]["rally"])),
                  "windows_crossing_contact_within_1s": int((W[s]["contacts_within"][:, -1] > 0).sum())}
              for s in W}
    data_info = {"counts": counts, "contacts_per_rally_mean": float(np.mean(n_contacts)),
                 "rally_duration_s_mean": float(np.mean([r.t[-1] for r, _ in rallies])), "end_reasons": ends,
                 "world": world.as_dict(), "sensor": sensor.as_dict()}
    _log(f"windows: {counts}")
    norm = F.JointNormalizer.fit(W["train"], spec.prefix_s)
    (out / "normalizer.json").write_text(json.dumps(norm.as_dict(), indent=1))
    data = {}
    for s in ("train", "val", "test"):
        y, ym = F.targets(W[s], norm)
        data[s] = {"x": F.inputs(W[s], spec.prefix_s), "y": y, "ym": ym}

    # ---- 2. backend timing (same network, same step)
    tcfg = JointTrainConfig(**cfg["train"])
    timing = time_backends(cfg["models"]["transformer_k3"], data, P, H, tcfg, cfg["backend_timing_steps"], out) \
        if cfg.get("backend_timing_steps") else {}

    # ---- 3. train
    infos = []
    for name, mspec in cfg["models"].items():
        mcfg = JointTrainConfig(**{**cfg["train"], "backend": mspec["backend"], "device": mspec.get("device", "mps")})
        if mspec["backend"] == "mlx":
            import mlx.core as mx
            mx.random.seed(seed)
        else:
            import torch
            torch.manual_seed(seed)
        model = build(mspec, P, H, mspec["backend"])
        _log(f"training {name} ({mspec['backend']})")
        fn = train_mlx if mspec["backend"] == "mlx" else train_torch
        infos.append(fn(model, data, mcfg, out, name, seed))
    (out / "training_summary.json").write_text(json.dumps({"models": infos, "backend_timing": timing}, indent=1))

    # ---- 4. evaluate on test (PyTorch on MPS)
    from rogernet.rally.nets_torch import load_npz
    wt = W["test"]
    an = F.anchors(wt)
    preds, extra = {}, {}
    parity = {}
    for name, mspec in cfg["models"].items():
        tm = build(mspec, P, H, "torch")
        load_npz(tm, out / "checkpoints" / f"{name}.npz")
        mu, logsig, wts = torch_predict(tm, data["test"]["x"])
        p, s = to_metric(mu, logsig, an, norm)
        preds[name] = (p, s, wts)
        if mspec["backend"] == "mlx":
            parity[name] = _parity(mspec, P, H, out / "checkpoints" / f"{name}.npz", data["test"]["x"][:256], tm)
    preds["constant velocity"] = (baselines.constant_velocity(wt, fps, H), None, None)
    # procedural on a declared subset: every n-th test window
    step = max(1, len(wt["rally"]) // cfg["procedural_eval_windows"])
    sub = np.arange(0, len(wt["rally"]), step)
    _log(f"procedural baseline on {len(sub)} test windows (every {step}th)")
    ok, proc = baselines.procedural(wt, sub, fps, H, K=3, seed=seed, cfg=world)
    rows, metrics, curve_rows = [], {}, []
    hs = cfg["report_horizons_s"]
    for name, (p, s, wts) in preds.items():
        r, js = ev.summarize(name, p, wt, fps, hs, weights=wts, sigma=s, n_boot=cfg["bootstrap"], seed=seed)
        rows += [["all test windows", *x] for x in r]
        metrics[name] = {"all_test": js, "consistency": ev.consistency_rates(p, wt, fps, wts)}
        r2, js2 = ev.summarize(name, p, wt, fps, hs, weights=wts, sigma=s, n_boot=cfg["bootstrap"], seed=seed, subset=ok)
        rows += [["procedural subset", *x] for x in r2]
        metrics[name]["procedural_subset"] = js2
        curve_rows += ev.curves(name, p, wt, fps, wts)
    wsub = {k: v[ok] for k, v in wt.items()}
    r3, js3 = ev.summarize("procedural (3 unweighted scenarios)", proc, wsub, fps, hs, n_boot=cfg["bootstrap"], seed=seed)
    rows += [["procedural subset", *x] for x in r3]
    metrics["procedural (3 unweighted scenarios)"] = {"procedural_subset": js3,
                                                      "consistency": ev.consistency_rates(proc, wsub, fps)}
    curve_rows += ev.curves("procedural (3 unweighted scenarios)", proc, wsub, fps)
    _csv(out / "data" / "metrics.csv", ["eval_set", "method", "forecast", "agent", "horizon_s", "split",
                                        "ADE_m", "ADE_lo", "ADE_hi", "FDE_m", "FDE_lo", "FDE_hi", "n_windows",
                                        "n_rallies"], rows)
    _csv(out / "data" / "error_by_horizon.csv", ["method", "agent", "t_s", "single_mean_err_m",
                                                 "joint_best_mean_err_m"], curve_rows)

    # ---- input removal: does the joint model USE the other agents? (interaction test)
    tm = build(cfg["models"]["transformer_k3"], P, H, "torch")
    load_npz(tm, out / "checkpoints" / "transformer_k3.npz")
    removal = []
    hi = H - 1
    for hide in ((), ("ball",), ("A",), ("B",)):
        x = F.inputs(wt, spec.prefix_s, hide=hide)
        mu, logsig, wts = torch_predict(tm, x)
        p, _ = to_metric(mu, logsig, an, norm)          # anchors stay the same: only the history is hidden
        err = ev.errors(p, wt)
        single = ev.choose_single(err, wts)
        for k in AGENTS:
            m, lo, hi_ = ev.cluster_bootstrap_mean(single[k][:, : hi + 1].mean(1), wt["rally"], cfg["bootstrap"], seed)
            removal.append(["+".join(hide) or "nothing hidden", k, f"{m:.4f}", f"{lo:.4f}", f"{hi_:.4f}"])
    _csv(out / "data" / "input_removal.csv", ["hidden_history", "agent", "ADE1.0_single_m", "lo", "hi"], removal)

    # ---- 5. a saved learned forecast on the demo situation (same rule as `rally demo`)
    fc_dir = _learned_demo_forecast(out, cfg, seed, tm, norm, spec, world, sensor, metrics)

    result = {"seed": seed, "data": data_info, "parity_mlx_vs_torch": parity, "metrics": metrics,
              "procedural_subset": {"requested": int(len(sub)), "state_estimated": int(len(ok))},
              "input_removal": removal, "seconds": time.perf_counter() - t_run, "learned_forecast": str(fc_dir)}
    (out / "metrics.json").write_text(json.dumps(result, indent=1, default=float))
    latest = out.parent / "latest"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(out.name)
    eval_plots.make_all(out)
    _log(f"done in {time.perf_counter() - t_run:.0f}s → {out.relative_to(project_root())}")
    return out


def _parity(mspec, P, H, npz, x, tmodel) -> dict:
    """Same weights in MLX (CPU and GPU) and PyTorch (MPS): max |difference| of the outputs."""
    import mlx.core as mx

    from rogernet.rally.nets_mlx import JointTransformer
    m = JointTransformer(P, H, **{k: mspec[k] for k in ("K", "d", "heads", "layers", "ff")})
    m.load_weights([(k, mx.array(v)) for k, v in np.load(npz).items()])
    mu_t, ls_t, lg_t = torch_predict(tmodel, x)
    res = {}
    for dev in ("cpu", "gpu"):
        mx.set_default_device(mx.cpu if dev == "cpu" else mx.gpu)
        mu, ls, lg = (np.array(v) for v in m(mx.array(x)))
        res[f"mlx_{dev}_vs_torch_mps_max_abs_mu"] = float(np.abs(mu - mu_t).max())
        wm = np.exp(lg - lg.max(1, keepdims=True))
        res[f"mlx_{dev}_vs_torch_mps_max_abs_weight"] = float(np.abs(wm / wm.sum(1, keepdims=True) - lg_t).max())
    mx.set_default_device(mx.gpu)
    return res


def _learned_demo_forecast(out: Path, cfg: dict, seed: int, tm, norm, spec, world, sensor, metrics) -> Path:
    from rogernet.rally.experiment import pick_demo
    i, rally, obs, c, _ = pick_demo(seed, world, sensor, cutoff_after_s=1.6, min_future_contacts=2)
    P, H, _ = spec.steps()
    w = {}
    for k in AGENTS:
        w[f"{k}_obs"] = obs[k][None, c - P + 1: c + 1].astype(np.float32)
        w[f"{k}_mask"] = obs[f"{k}_mask"][None, c - P + 1: c + 1]
    mu, logsig, wts = torch_predict(tm, F.inputs(w, spec.prefix_s))
    an = F.anchors(w)
    pred, sig = to_metric(mu, logsig, an, norm)
    t0 = float(rally.t[c])
    tgrid = t0 + np.arange(0, H + 1) / spec.fps
    order = np.argsort(-wts[0])                        # declared display rule: by model weight
    ece = metrics["transformer_k3"]["all_test"].get("weight_calibration", {}).get("@1.0", {}).get("ece")
    cands = []
    for rank, k in enumerate(order):
        paths = {a: np.concatenate([an[a][0][None], pred[a][0, k]], 0) for a in AGENTS}
        flags = check_candidate(
            tgrid, paths["ball"], {"A": paths["A"], "B": paths["B"]}, [],
            last_obs=fio.last_observed(obs, c))
        cands.append({"id": "ABC"[rank], "label": f"Mode {'ABC'[rank]}", "weight": float(wts[0, k]),
                      "weight_kind": f"model weight (softmax of the mixture logits; test ECE {ece:.3f} at 1.0 s — "
                                     "not a calibrated probability)" if ece is not None else "model weight",
                      "rule": f"network output mode {k}", "t": schema.arr(tgrid), "ball": schema.arr(paths["ball"]),
                      "A": schema.arr(paths["A"]), "B": schema.arr(paths["B"]), "events": [],
                      "events_predicted": False,
                      "sigma_m": {a: schema.arr(np.concatenate([[0.0], sig[a][0, k]])) for a in AGENTS},
                      "end_reason": "time limit (1.0 s direct forecast)", "n_future_contacts": None, "flags": flags})
    ckpt = out / "checkpoints" / "transformer_k3.npz"
    fc = fio.base_forecast(
        scenario_id=f"synthetic-rally{i:03d}-cut{t0:.2f}s", seed=seed, t0=t0,
        observed=fio.observed_block(rally.t, obs, c),
        model={"name": "joint transformer K=3 (learned)", "kind": "learned (MLX-trained, evaluated in PyTorch)",
               "checkpoint": str(ckpt.relative_to(project_root())), "checkpoint_sha256": schema.sha256_of(ckpt),
               "inputs_used": "last 1.0 s of ball + Player A + Player B detections with visibility flags"},
        inputs={"source": "synthetic world: rogernet.rally.world (demo stream, never in training)",
                "world_seed": [seed, 1_000_000 + i], "sensor": sensor.as_dict()},
        quantities=fio.synthetic_quantities(sensor.as_dict(), "joint transformer"),
        candidates=cands,
        display_rule="the 3 network modes sorted by model weight (highest first); weights come only from the model",
        uncertainty={"per_candidate_sigma_m": "isotropic Gaussian spread predicted per agent and horizon (sigma_m)",
                     "weights": "model weights; see weight_kind for their measured calibration",
                     "events": "this model predicts positions only: no contacts, bounces or point ends"},
        limitations=["direct 1.0 s forecast; no events", "synthetic training data only",
                     "the first sample of each candidate is the last DETECTED position (anchor)"],
        horizon={"time_limit_s": spec.horizon_s, "max_future_contacts": None})
    d = out / "learned_forecast"
    schema.save_forecast(d / "forecast.json", fc)
    t_end = float(tgrid[-1])
    schema.save_truth(d / "truth.json", d / "forecast.json", fio.truth_block(rally, t0, t_end))
    fc, truth = schema.load_pair(d / "forecast.json", d / "truth.json")
    rc = render.RenderConfig()
    (d / "render_config.json").write_text(json.dumps(rc.as_dict(), indent=1))
    render.render_all(fc, d / "figures", rc, truth)
    return d
