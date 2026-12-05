# ------------------------------------------------------------
# experiment.py — the player transformer, end to end from ONE command:
#     python -m rogernet motion train configs/motion_mocap.yaml --seed 0
#
#   1. read every Tennis-MoCap take (measured), audit it (frame counts, glitches, bone lengths)
#   2. 4 leave-people-out folds; per fold: windows → baselines (zero velocity, constant
#      velocity, motion matching) → GRU (PyTorch MPS) + player transformer (MLX GPU training,
#      PyTorch MPS evaluation of the same weights)
#   3. pool the 4 test sets (each of the 16 players scored once, by a model that never saw them)
#      → errors by horizon, joint, stroke, player; bone-length plausibility
#   4. save example forecasts (one declared window per fold) for the figures, then figures + PDF
# Output: runs/motion_mocap/<time>_seed<N>/ (+ `latest`)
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
from rogernet.motion import baselines as B
from rogernet.motion import evaluate as ev
from rogernet.motion import mocap
from rogernet.motion import windows as W
from rogernet.motion.train import MotionTrainConfig, train_mlx, train_torch


def _log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def _csv(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _torch_predict(model, x: np.ndarray, device="mps") -> np.ndarray:
    import torch

    dev = torch.device(device if torch.backends.mps.is_available() else "cpu")
    model.to(dev).eval()
    with torch.no_grad():
        return np.concatenate(
            [
                model(torch.tensor(x[s : s + 2048], device=dev)).float().cpu().numpy()
                for s in range(0, len(x), 2048)
            ]
        )


def _load_npz(model, path):
    import torch

    z = np.load(path)
    model.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files}, strict=True)
    return model


def _example_index(w: dict, takes, rule: dict) -> int | None:
    """Declared rule: first test take (file name order) of the chosen stroke; cutoff nearest t."""
    files = sorted(
        {takes[i].file for i in np.unique(w["take"]) if takes[i].stroke == rule["stroke"]}
    )
    if not files:
        return None
    ti = next(i for i, t in enumerate(takes) if t.file == files[0])
    cand = np.where(w["take"] == ti)[0]
    return int(cand[np.argmin(np.abs(w["t0_s"][cand] - rule["near_t0_s"]))])


ARCH = {
    "frame": ("PlayerTransformer", "mlx"),
    "joint": ("PlayerJointTransformer", "mlx"),
    "gru": ("PlayerGRU", "torch"),
}


def _fit_and_predict(
    name: str, ms: dict, data: dict, tcfg, out: Path, f: int, seed: int, P: int, H: int, preds: dict
) -> dict:
    """Train one network (MLX for transformers, PyTorch MPS for the GRU), then predict the test
    windows with the PyTorch twin on MPS from the saved validation checkpoint."""
    import torch

    from rogernet.motion import nets

    cls, backend = ARCH[ms["arch"]]
    kw = {k: v for k, v in ms.items() if k != "arch"}
    tag = f"{name.replace(' ', '_')}_fold{f}"
    if backend == "mlx":
        import mlx.core as mx

        from rogernet.motion import nets_mlx

        mx.random.seed(seed)
        info = train_mlx(getattr(nets_mlx, cls)(P, H, **kw), data, tcfg, out, tag, seed)
    else:
        torch.manual_seed(seed)
        info = train_torch(getattr(nets, cls)(P, H, **kw), data, tcfg, out, tag, seed)
    ck = out / "checkpoints" / f"{tag}.npz"
    preds[name] = _torch_predict(_load_npz(getattr(nets, cls)(P, H, **kw), ck), data["test"]["x"])
    if backend == "mlx":  # the same weights in MLX (CPU, full float32) vs PyTorch MPS
        import mlx.core as mx

        from rogernet.motion import nets_mlx

        m = getattr(nets_mlx, cls)(P, H, **kw)
        m.load_weights([(k, mx.array(v)) for k, v in np.load(ck).items()])
        with mx.stream(mx.cpu):
            info["mlx_cpu_vs_torch_mps_max_abs_dm"] = float(
                np.abs(np.array(m(mx.array(data["test"]["x"][:256]))) - preds[name][:256]).max()
            )
    return {**info, "name": name, "arch": ms["arch"]}


def run(config_path: str, seed: int | None = None, quick: bool = False) -> Path:
    cfg = yaml.safe_load((project_root() / config_path).read_text())
    if seed is not None:
        cfg["seed"] = seed
    if quick:
        cfg["train"]["epochs"], cfg["folds"] = 2, 2
    seed = cfg["seed"]
    spec = W.MotionWindowSpec(**cfg["window"])
    P, H, _ = spec.steps()
    out = (
        project_root()
        / "runs"
        / (cfg["experiment"] + ("_quick" if quick else ""))
        / f"{datetime.now():%Y%m%d-%H%M%S}_seed{seed}"
    )
    for d in ("data", "logs", "checkpoints", "figures"):
        (out / d).mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out / "environment.json").write_text(json.dumps(envrecord.collect(), indent=1))
    t_run = time.perf_counter()

    takes = mocap.load_all()
    audit = mocap.audit(takes)
    (out / "data" / "audit.json").write_text(json.dumps(audit, indent=1))
    folds = W.people_folds(audit["players"], seed, n_folds=4, n_val=cfg["val_players"])[
        : cfg["folds"]
    ]
    (out / "folds.json").write_text(json.dumps(folds, indent=1))
    _log(
        f"{audit['files_used']} takes, {audit['n_players']} players, {audit['minutes']} min; {len(folds)} folds"
    )

    tcfg = MotionTrainConfig(**cfg["train"])
    methods = ["zero velocity", "constant velocity", "motion matching (5 nearest)", *cfg["models"]]
    pooled = {m: [] for m in methods}
    pooled_w: list[dict] = []
    infos, examples, skipped = [], [], 0
    for f, fold in enumerate(folds):
        ws = {s: W.make_windows(takes, fold[s], spec) for s in ("train", "val", "test")}
        skipped += int(sum(int(w["skipped_glitch_windows"]) for w in ws.values()))
        if cfg.get("hip_frame"):  # every frame seen from its own hips (the Mac app's view)
            ws = {s: W.hip_frame(w) for s, w in ws.items()}
        if cfg.get("augment_mirror"):  # TRAINING windows only (declared ablation)
            ws["train"] = W.concat(ws["train"], W.mirror(ws["train"]))
        data = {
            s: {"x": W.inputs(ws[s], spec), "y": W.targets(ws[s])} for s in ("train", "val", "test")
        }
        _log(
            f"fold {f}: test {fold['test']} · windows train {len(data['train']['x'])}, val {len(data['val']['x'])}, "
            f"test {len(data['test']['x'])}"
        )
        wt = ws["test"]
        preds = {
            "zero velocity": B.zero_velocity(wt, H),
            "constant velocity": B.constant_velocity(wt, spec, H),
            "motion matching (5 nearest)": B.MotionMatching(cfg["motion_matching_k"])
            .fit(ws["train"], data["train"]["y"], spec)
            .predict(wt),
        }
        for name, ms in cfg["models"].items():
            infos.append(
                {**_fit_and_predict(name, ms, data, tcfg, out, f, seed, P, H, preds), "fold": f}
            )
        _log(
            f"fold {f}: "
            + ", ".join(
                f"{i['name']} best epoch {i['best_epoch']} ({i['seconds']:.0f}s)"
                for i in infos
                if i["fold"] == f
            )
        )
        for m in methods:
            pooled[m].append(W.to_positions(preds[m], wt))
        pooled_w.append(wt)
        ex = _example_index(wt, takes, cfg["example"])
        if ex is not None:
            examples.append(
                {
                    "fold": f,
                    "file": takes[int(wt["take"][ex])].file,
                    "player": str(wt["player"][ex]),
                    "stroke": str(wt["stroke"][ex]),
                    "t0_s": float(wt["t0_s"][ex]),
                    "prefix": wt["prefix"][ex],
                    "future": wt["future"][ex],
                    **{
                        m: W.to_positions(
                            preds[m][ex : ex + 1], {"prefix": wt["prefix"][ex : ex + 1]}
                        )[0]
                        for m in methods
                    },
                }
            )
    # ---- pool the held-out folds (each player scored once)
    wall = {
        k: np.concatenate([w[k] for w in pooled_w])
        for k in ("prefix", "future", "take", "player", "stroke")
    }
    rows, metrics, curves = [], {}, []
    for m in methods:
        pp = np.concatenate(pooled[m])
        r, js = ev.summarize(
            m, pp, wall, spec.fps, cfg["report_horizons_s"], cfg["bootstrap"], seed
        )
        rows += r
        metrics[m] = js
        curves += ev.curve(m, pp, wall, spec.fps)
    _csv(
        out / "data" / "metrics.csv",
        ["method", "error", "horizon_s", "split", "mm", "lo", "hi", "n_windows", "n_takes"],
        rows,
    )
    _csv(
        out / "data" / "error_by_horizon.csv",
        ["method", "t_s", "body_shape_mm", "global_mm", "root_mm"],
        curves,
    )
    np.savez_compressed(
        out / "data" / "examples.npz",
        **{
            f"{i}__{k}": np.asarray(v)
            for i, e in enumerate(examples)
            for k, v in e.items()
            if isinstance(v, np.ndarray)
        },
    )
    (out / "data" / "examples.json").write_text(
        json.dumps(
            [{k: v for k, v in e.items() if not isinstance(v, np.ndarray)} for e in examples],
            indent=1,
        )
    )
    val = {}
    for i in infos:
        val.setdefault(i["name"], []).append(i["best_val_loss_dm2"])
    selected = min(val, key=lambda k: float(np.mean(val[k])))  # declared rule: validation only
    result = {
        "seed": seed,
        "selected_by_validation": selected,
        "mean_best_val_loss_dm2": {k: float(np.mean(v)) for k, v in val.items()},
        "audit": {k: v for k, v in audit.items() if k != "per_take"},
        "windows_skipped_glitch_rule": skipped,
        "n_test_windows_pooled": len(wall["take"]),
        "folds": folds,
        "training": infos,
        "metrics": metrics,
        "seconds": time.perf_counter() - t_run,
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=1, default=float))
    latest = out.parent / "latest"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(out.name)
    from rogernet.motion import plots

    plots.make_all(out)
    _log(f"done in {time.perf_counter() - t_run:.0f}s → {out}")
    return out
