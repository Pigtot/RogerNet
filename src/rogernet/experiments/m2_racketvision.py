# m2_racketvision.py — causal 2D ball forecasting on manually labelled match clips.

from __future__ import annotations

import csv
import json
import os
import tempfile
import time
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml

from rogernet import envrecord
from rogernet.config import load_yaml, outputs_root, project_root
from rogernet.data.racketvision import RacketVisionSpec, load_racketvision
from rogernet.evaluation.metrics import step_errors
from rogernet.evaluation.racketvision import paired_effect, score_forecasts
from rogernet.models.baselines import constant_velocity, last_position
from rogernet.models.features import N_CONTEXT_FEATURES, Normalizer, racket_visibility, to_tensors
from rogernet.models.rnn import GRUForecaster
from rogernet.models.transformer import TransformerForecaster
from rogernet.training.train import TrainConfig, pick_device, predict_positions, train_model

MODELS = {"GRU": GRUForecaster, "transformer": TransformerForecaster}
CROSS_ATTENTION = "transformer cross-attention"
CROSS_CONTROL = "transformer cross-attention control"


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _with_targets(windows: dict) -> dict:
    has_target = windows["future_mask"].any(axis=1)
    return {name: values[has_target] for name, values in windows.items()}


def _at_nominal_horizons(windows: dict, horizons: np.ndarray) -> dict:
    # Label availability and label timestamps must not change a model's forecast.
    prefix = {key: windows[key] for key in ("prefix_obs", "prefix_mask", "prefix_t")}
    return {**prefix, "future_t": np.broadcast_to(horizons, (len(prefix["prefix_obs"]), len(horizons)))}


def _model_inputs(tensors: dict, ball_features: int, use_racket: bool) -> dict:
    inputs = {key: tensors[key] for key in ("x", "mask", "anchor")}
    if not use_racket and inputs["x"].shape[-1] > ball_features:
        # The two arms keep the same architecture and weight initialization.
        inputs["x"] = inputs["x"].clone()
        inputs["x"][..., ball_features:] = 0
    return inputs


def _backend(cfg: TrainConfig, norm: Normalizer):
    if cfg.backend == "mlx":
        os.environ["MLX_ENABLE_TF32"] = "1" if cfg.mlx_tf32 else "0"
        import mlx.core as mx

        from rogernet.training import train_mlx

        if cfg.device != "auto":
            devices = {"cpu": mx.cpu, "mps": mx.gpu, "gpu": mx.gpu}
            mx.set_default_device(devices[cfg.device])
        return (train_mlx.BUILDERS, train_mlx.train_model, mx.random.seed,
                partial(train_mlx.predict_positions, norm=norm))
    if cfg.backend == "torch":
        return (MODELS, train_model, torch.manual_seed,
                partial(predict_positions, norm=norm, device=pick_device(cfg.device)))
    raise ValueError(f"Unknown training backend {cfg.backend!r}")


def _preview(path: Path, stable: Path, history: list[dict], sample: dict, status: str) -> None:
    from rogernet.plotting.live_training import render_preview

    render_preview(path, history=history, sample=sample, status=status)
    stable.parent.mkdir(parents=True, exist_ok=True)
    # Swap a fully written PNG into place so viewers never read a partial image.
    with tempfile.TemporaryDirectory(dir=stable.parent) as temp:
        stage = Path(temp) / stable.name
        stage.write_bytes(path.read_bytes())
        stage.replace(stable)


def plot(run_dir: Path) -> list[Path]:
    from rogernet.plotting.m2_figures import plot as plot_figures

    return plot_figures(run_dir)


def run(config_path: str, seed: int | None = None, device: str | None = None,
        backend: str | None = None, live: bool = False, racket_ablation: bool = False,
        cross_attention: bool = False) -> Path:
    cfg = load_yaml(config_path)
    if seed is not None:
        cfg["seed"] = seed
    if device is not None:
        cfg["train"]["device"] = device
    if backend is not None:
        cfg["train"]["backend"] = backend
    seed = cfg["seed"]
    # All modes publish to the same PNG watched by the preview window.
    stable_path = outputs_root() / "live" / f"{cfg['experiment']}.png"
    cross_attention = cross_attention or cfg.get("cross_attention", False)
    racket_ablation = racket_ablation or cross_attention or cfg.get("racket_ablation", False)
    if racket_ablation:
        cfg["racket_ablation"] = True
    if cross_attention:
        cfg["cross_attention"] = True
    arms = (False, True) if racket_ablation else (False,)
    suffix = "_fusion" if cross_attention else "_racket" if racket_ablation else ""
    experiment = cfg["experiment"] + suffix
    spec = RacketVisionSpec(**{**cfg["window"], "include_racket": racket_ablation})
    horizons = np.asarray(spec.horizons_s, dtype=float)
    train_cfg = TrainConfig(**cfg["train"])

    # --- Match split and training-only normalization ---
    started = time.perf_counter()
    dataset = load_racketvision(spec)
    usable = {split: _with_targets(dataset.windows[split]) for split in ("train", "val")}
    if any(not len(windows["prefix_obs"]) for windows in usable.values()):
        raise ValueError("RacketVision train and validation splits each need supported manual targets")
    if not len(dataset.windows["test"]["prefix_obs"]):
        raise ValueError("RacketVision test split has no windows with a usable prefix")
    if not dataset.windows["test"]["future_mask"].any():
        raise ValueError("RacketVision test split has no supported manual targets")
    norm = Normalizer.fit(usable["train"], spec.prefix_s, include_racket=racket_ablation)
    tensors = {split: to_tensors(windows, norm) for split, windows in usable.items()}
    ball_features = len(norm.pos_scale) + N_CONTEXT_FEATURES
    input_features = tensors["train"]["x"].shape[-1]

    run_dir = project_root() / "runs" / experiment / f"{datetime.now():%Y%m%d-%H%M%S-%f}_seed{seed}"
    for subdir in ("data", "figures"):
        (run_dir / subdir).mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    _write_json(run_dir / "environment.json", envrecord.collect())
    _write_json(run_dir / "splits.json", dataset.splits)
    _write_json(run_dir / "data" / "provenance.json", dataset.provenance)
    _write_json(run_dir / "normalizer.json", norm.as_dict())
    counts = {
        split: {
            "matches": len(dataset.splits[split]),
            "eligible_windows": len(windows["prefix_obs"]),
            "supervised_windows": int(windows["future_mask"].any(axis=1).sum()),
            "targets_by_horizon": windows["future_mask"].sum(axis=0).tolist(),
        }
        for split, windows in dataset.windows.items()
    }
    if racket_ablation:
        for split, windows in dataset.windows.items():
            visible = racket_visibility(windows).any(axis=(1, 2))
            counts[split]["windows_with_racket"] = int(visible.sum())
            counts[split]["targets_with_racket"] = (
                windows["future_mask"] & visible[:, None]
            ).sum(axis=0).tolist()
    print(f"RacketVision run {run_dir}", flush=True)
    print(f"RacketVision coverage: {counts}", flush=True)

    # --- Select the constant-velocity baseline using validation labels only ---
    validation = usable["val"]
    val_requested = _at_nominal_horizons(validation, horizons)
    choices = cfg.get("baselines", {}).get("cv_K", [2, 3, 5])

    def validation_error(k: int) -> float:
        errors = step_errors(constant_velocity(val_requested, k), validation["future_true"])
        return float(errors[validation["future_mask"]].mean())

    best_k = min(choices, key=validation_error)

    # Prefer a validation example with both scoring labels and some visible racket context.
    display_score = 2 * validation["future_mask"].sum(axis=1)
    if racket_ablation:
        display_score += racket_visibility(validation).any(axis=(1, 2))
    ix = int(np.argmax(display_score))
    val_one = {name: tensors["val"][name][ix:ix + 1] for name in ("x", "mask", "anchor")}
    height, width = dataset.image_shape
    sample = {
        "clip": str(validation["clip_id"][ix]),
        "split": "Validation",
        "frame_size": (width, height),
        "t_past": validation["prefix_t"][ix],
        "past_xy": validation["prefix_obs"][ix],
        "t_future": horizons,
        "t_truth": validation["future_t"][ix],
        "truth_xy": validation["future_true"][ix],
    }
    preview_path = run_dir / "figures" / "live.png"

    def snapshot(name, model, example, status):
        sample.update(model=name, pred_xy=predict(model, example)[0])
        np.savez_compressed(run_dir / "data" / "preview_validation.npz", **sample)
        _preview(preview_path, stable_path, history, sample, status)

    def live_callback(name, model, example):
        def on_epoch(epoch: int, training: float, val: float) -> None:
            history.append({"model": name, "epoch": epoch, "train_loss": training, "val_loss": val})
            snapshot(name, model, example, "Training")

        return on_epoch

    # --- Train each comparison arm before opening the held-out score table ---
    builders, trainer, seed_model, predict = _backend(train_cfg, norm)
    fit_info, trained = [], {}
    model_specs = [(name, name) for name in MODELS]
    if cross_attention:
        model_specs.append((CROSS_ATTENTION, "transformer"))
    for with_racket in arms:
        history = []
        arm = "Ball + racket" if with_racket else "Ball only"
        sample["input_mode"] = arm
        if with_racket:
            sample["past_racket_xy"] = np.where(
                racket_visibility(validation)[ix, ..., None], validation["prefix_racket"][ix], np.nan
            )
        train_inputs = {**tensors["train"], **_model_inputs(tensors["train"], ball_features, with_racket)}
        val_inputs = {**tensors["val"], **_model_inputs(tensors["val"], ball_features, with_racket)}
        example = _model_inputs(val_one, ball_features, with_racket)
        for name, family in model_specs:
            model_kwargs = {**cfg["models"][family.lower()], "position_dims": 2,
                            "input_features": input_features}
            if name == CROSS_ATTENTION:
                model_kwargs["racket_cross_attention"] = True
                label = CROSS_ATTENTION if with_racket else CROSS_CONTROL
                checkpoint = "transformer_cross_attention" if with_racket else "transformer_cross_control"
            else:
                label = f"{name} + racket" if with_racket else name
                checkpoint = name.lower() + ("_racket" if with_racket else "")
            seed_model(seed)
            model = builders[family](len(horizons), **model_kwargs)
            callback = live_callback(name, model, example) if live else None
            info = trainer(model, train_inputs, val_inputs, train_cfg, run_dir, checkpoint, seed,
                           on_epoch=callback)
            trained[label] = (model, with_racket)  # weights restored from the best validation epoch
            fit_info.append({**info, "method": label, "inputs": arm, "model_kwargs": model_kwargs})
            print(f"{label}: best validation loss {info['best_val_loss']:.4g} "
                  f"at epoch {info['best_epoch'] + 1} on {info['device']}", flush=True)
    _write_json(run_dir / "training_summary.json", fit_info)

    # --- Final held-out evaluation ---
    test = dataset.windows["test"]
    requested = _at_nominal_horizons(test, horizons)
    test_tensors = to_tensors(test, norm)
    test_inputs = {with_racket: _model_inputs(test_tensors, ball_features, with_racket)
                   for with_racket in arms}
    predictions = {
        "last position": last_position(requested, len(horizons)),
        "constant velocity": constant_velocity(requested, best_k),
        **{name: predict(model, test_inputs[with_racket])
           for name, (model, with_racket) in trained.items()},
    }
    np.savez_compressed(run_dir / "data" / "test_predictions.npz", **test,
                        nominal_horizons_s=horizons, **predictions)
    n_boot = cfg.get("bootstrap", 1000)
    scores = score_forecasts(predictions, test, horizons, seed, n_boot)
    _write_csv(run_dir / "data" / "metrics.csv", scores)
    result = {
        "seed": seed,
        "source": "RacketVision tennis",
        "evaluation_split": "test",
        "units": "pixels",
        "counts": counts,
        "target_tolerance_s": spec.target_tolerance_s,
        "image_size_px": [width, height],
        "baseline_cv_K": best_k,
        "model_input_features": input_features,
        "metrics": scores,
        "seconds": time.perf_counter() - started,
    }
    if racket_ablation:
        available = racket_visibility(test).any(axis=(1, 2))
        pairs = {name: (predictions[name], predictions[f"{name} + racket"]) for name in MODELS}
        if cross_attention:
            pairs[CROSS_ATTENTION] = (predictions[CROSS_CONTROL], predictions[CROSS_ATTENTION])
        effects = paired_effect(pairs, test, horizons, available, seed, n_boot)
        _write_csv(run_dir / "data" / "racket_effect.csv", effects)
        result["racket_effect"] = effects
        if cross_attention:
            # The fusion comparison changes architecture; the racket comparison above holds it fixed.
            pairs = {CROSS_ATTENTION: (predictions["transformer + racket"], predictions[CROSS_ATTENTION])}
            effects = paired_effect(pairs, test, horizons, available, seed, n_boot)
            _write_csv(run_dir / "data" / "fusion_effect.csv", effects)
            result["fusion_effect"] = effects
    _write_json(run_dir / "metrics.json", result)
    plot(run_dir)
    if live:
        chosen = "transformer + racket" if racket_ablation else "transformer"
        display_name = "transformer"
        if cross_attention:
            chosen = display_name = CROSS_ATTENTION
        final_model, final_arm = trained[chosen]
        snapshot(display_name, final_model, _model_inputs(val_one, ball_features, final_arm),
                 "Complete · best validation checkpoint")
    # Preserve previous runs while replacing the pointer only after outputs are complete.
    with tempfile.TemporaryDirectory(dir=run_dir.parent) as temp:
        latest = Path(temp) / "latest"
        latest.symlink_to(run_dir.name)
        latest.replace(run_dir.parent / "latest")
    return run_dir
