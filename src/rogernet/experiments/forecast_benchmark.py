# Train short-horizon ball forecasters on the same data, then open the test split once.
from __future__ import annotations

import argparse
import csv
from datetime import datetime

import numpy as np
import yaml

from rogernet import envrecord
from rogernet.config import load_yaml, project_root
from rogernet.data.racketvision import RacketVisionSpec, load_racketvision
from rogernet.evaluation.forecast_benchmark import summarize_benchmark
from rogernet.evaluation.metrics import step_errors
from rogernet.experiments.racketvision_protocol import (
    prediction_inputs,
    training_backend,
    windows_with_targets,
)
from rogernet.models.baselines import constant_velocity, last_position
from rogernet.models.features import Normalizer, prefix_tensors, to_tensors
from rogernet.run_io import write_csv, write_json
from rogernet.training.train import TrainConfig


def builders_for(settings, normalizer):
    base, train, seed_model, predict = training_backend(settings, normalizer)
    if settings.backend == "mlx":
        from rogernet.models.mlx_time_series import MLXInvertedTransformer, MLXTSMixer

        extra = {"iTransformer": MLXInvertedTransformer, "TSMixer": MLXTSMixer}
    else:
        from rogernet.models.time_series import InvertedTransformer, TSMixer

        extra = {"iTransformer": InvertedTransformer, "TSMixer": TSMixer}
    return (
        {
            "RogerNet": base["transformer"],
            "RogerNet v1": base["transformer"],
            "GRU": base["GRU"],
            **extra,
        },
        train,
        seed_model,
        predict,
    )


def fit_methods(cfg, norm, supervised, horizons, run):
    settings = TrainConfig(**cfg["train"])
    builders, train, seed_model, predict = builders_for(settings, norm)
    train_data, validation = (to_tensors(supervised[key], norm) for key in ("train", "val"))
    _, steps, features = train_data["x"].shape
    trained, summary, history = {}, [], []
    for seed in cfg["seeds"]:
        seed_dir = run / f"seed{seed}"
        seed_dir.mkdir()
        for name, options in cfg["models"].items():
            kwargs = dict(options, input_features=features, position_dims=len(norm.pos_scale))
            if name in ("iTransformer", "TSMixer"):
                kwargs["prefix_steps"] = steps
            seed_model(seed)
            model = builders[name](len(horizons), **kwargs)
            info = train(model, train_data, validation, settings, seed_dir, name, seed)
            trained[name, seed] = model
            summary.append(
                {
                    "method": name,
                    "seed": seed,
                    "parameters": info["params"],
                    "epochs_run": info["epochs_run"],
                    "best_epoch": info["best_epoch"] + 1,
                    "best_val_loss": info["best_val_loss"],
                    "steps": info["steps"],
                    "seconds": info["seconds"],
                    "device": info["device"],
                }
            )
            with (seed_dir / "logs" / f"{name}_epochs.csv").open() as stream:
                for row in csv.DictReader(stream):
                    history.append(
                        {
                            "method": name,
                            "seed": seed,
                            "epoch": int(row["epoch"]) + 1,
                            "train_loss_mean": row["train_loss_mean"],
                            "val_loss": row["val_loss"],
                        }
                    )
            print(
                f"{name}, seed {seed}: best validation loss {info['best_val_loss']:.4f}", flush=True
            )
    write_csv(run / "training.csv", summary)
    write_csv(run / "epochs.csv", history)
    return trained, predict


def run(config_path, backend=None, *, seed=None, device=None):
    cfg = load_yaml(config_path)
    if seed is not None:
        cfg["seeds"] = [seed]
    if device is not None:
        cfg["train"]["device"] = device
    if backend:
        cfg["train"]["backend"] = backend
    spec = RacketVisionSpec(**cfg["window"])
    horizons = np.asarray(spec.horizons_s)
    data = load_racketvision(spec)
    if data.provenance["revision"] != cfg["source_revision"]:
        raise ValueError("The local RacketVision revision differs from the benchmark configuration")
    run_dir = (
        project_root() / "runs/forecast_benchmark" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    write_json(run_dir / "environment.json", envrecord.collect())
    write_json(run_dir / "splits.json", data.splits)
    supervised = {key: windows_with_targets(data.windows[key]) for key in ("train", "val")}
    norm = Normalizer.fit(supervised["train"], spec.prefix_s)
    write_json(run_dir / "normalizer.json", norm.as_dict())
    val = supervised["val"]
    val_prefix = prediction_inputs(val, horizons)

    def validation_error(k):
        error = step_errors(constant_velocity(val_prefix, k), val["future_true"])
        return error[val["future_mask"]].mean()

    best_k = min(cfg["cv_points"], key=validation_error)
    trained, predict = fit_methods(cfg, norm, supervised, horizons, run_dir)
    test = data.windows["test"]
    prefix = prediction_inputs(test, horizons)
    inputs = prefix_tensors(prefix, norm)
    # Parameter-free methods have one prediction per window, shared by every seed.
    forecasts = {
        ("Last position", "fixed"): last_position(prefix, len(horizons)),
        ("Constant velocity", "fixed"): constant_velocity(prefix, best_k),
    }
    forecasts.update({key: predict(model, inputs) for key, model in trained.items()})
    if not all(np.isfinite(pred).all() for pred in forecasts.values()):
        raise FloatingPointError("A model produced a non-finite forecast")
    np.savez_compressed(
        run_dir / "predictions.npz",
        **test,
        nominal_horizons_s=horizons,
        **{f"{name}_{seed}": pred for (name, seed), pred in forecasts.items()},
    )
    errors = {key: step_errors(pred, test["future_true"]) for key, pred in forecasts.items()}
    summarize_benchmark(errors, test, cfg, run_dir)
    counts = {
        key: {
            "groups": len(data.splits[key]),
            "eligible": len(w["future_mask"]),
            "supervised": int(w["future_mask"].any(axis=1).sum()),
            "targets": w["future_mask"].sum(axis=0).tolist(),
        }
        for key, w in data.windows.items()
    }
    write_json(
        run_dir / "protocol.json",
        {
            "source_revision": data.provenance["revision"],
            "split": data.provenance["split"],
            "image_height_width": data.image_shape,
            "constant_velocity_points": best_k,
            "counts": counts,
        },
    )
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare short-horizon ball forecasts on held-out RacketVision clips."
    )
    parser.add_argument("--config", default="configs/forecast_benchmark.yaml")
    parser.add_argument("--backend", choices=["torch", "mlx"])
    args = parser.parse_args()
    print(run(args.config, args.backend))
