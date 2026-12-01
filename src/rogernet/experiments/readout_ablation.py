# Select an ordered ball-forecast readout using train and validation clips only.
from __future__ import annotations

import argparse
from datetime import datetime

import numpy as np
import yaml

from rogernet.config import load_yaml, project_root
from rogernet.data.racketvision import RacketVisionSpec, load_racketvision
from rogernet.evaluation.metrics import step_errors
from rogernet.experiments.forecast_benchmark import builders_for
from rogernet.experiments.racketvision_protocol import windows_with_targets
from rogernet.models.features import Normalizer, prefix_tensors, to_tensors
from rogernet.run_io import write_csv, write_json
from rogernet.training.train import TrainConfig


def run(benchmark_config="configs/forecast_benchmark.yaml"):
    cfg = load_yaml(benchmark_config)
    spec = RacketVisionSpec(**cfg["window"])
    horizons = spec.horizons_s
    # The model-selection study never opens a test video or its ball annotations.
    dataset = load_racketvision(spec, splits=("train", "val"))
    if dataset.provenance["revision"] != cfg["source_revision"]:
        raise ValueError("Study configuration requires its pinned RacketVision revision")
    train_windows = windows_with_targets(dataset.windows["train"])
    validation = windows_with_targets(dataset.windows["val"])
    norm = Normalizer.fit(train_windows, spec.prefix_s)
    train_inputs, val_inputs = (to_tensors(w, norm) for w in (train_windows, validation))
    prefix = prefix_tensors(validation, norm)
    prefix_steps, input_features = train_inputs["x"].shape[1:]
    settings = TrainConfig(**cfg["train"])
    builders, train, initialize_seed, predict = builders_for(settings, norm)
    base = (
        cfg["models"]["RogerNet v1"]
        if "RogerNet v1" in cfg["models"]
        else cfg["models"]["RogerNet"]
    )
    ordered = {"readout": "ordered", "prefix_steps": prefix_steps}
    motion = {"local_motion": True}
    # The capacity control and TSMixer are comparisons outside model selection.
    variants = {
        "v1": base,
        "motion": {**base, **motion},
        "ordered": {**base, **ordered},
        "ordered_motion": {**base, **ordered, **motion},
        "cls_mlp_control": {**base, "readout": "cls_mlp"},
        "TSMixer": {**cfg["models"]["TSMixer"], "prefix_steps": prefix_steps},
    }
    candidates = ("v1", "motion", "ordered", "ordered_motion")
    run_dir = project_root() / "runs/readout_ablation" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump({**cfg, "models": variants}, sort_keys=False)
    )
    write_json(run_dir / "splits.json", dataset.splits)
    write_json(run_dir / "normalizer.json", norm.as_dict())
    rows = []
    for seed in cfg["seeds"]:
        destination = run_dir / f"seed{seed}"
        destination.mkdir()
        for name, options in variants.items():
            initialize_seed(seed)
            family = "TSMixer" if name == "TSMixer" else "RogerNet"
            model = builders[family](
                len(horizons), **options, position_dims=2, input_features=input_features
            )
            info = train(model, train_inputs, val_inputs, settings, destination, name, seed)
            forecast = predict(model, prefix)
            if not np.isfinite(forecast).all():
                raise FloatingPointError(
                    f"Non-finite validation prediction for {name}, seed {seed}"
                )
            errors = step_errors(forecast, validation["future_true"])
            for j, horizon in enumerate(horizons):
                supported = validation["future_mask"][:, j]
                rows.append(
                    {
                        "model": name,
                        "seed": seed,
                        "horizon_s": horizon,
                        "mean_error_px": errors[supported, j].mean(),
                        "n_targets": int(supported.sum()),
                        "parameters": info["params"],
                        "best_epoch": info["best_epoch"] + 1,
                        "epochs_run": info["epochs_run"],
                        "best_val_loss": info["best_val_loss"],
                    }
                )
            print(
                f"{name}, seed {seed}: {rows[-2]['mean_error_px']:.2f} / "
                f"{rows[-1]['mean_error_px']:.2f} validation pixels",
                flush=True,
            )
    write_csv(run_dir / "validation.csv", rows)

    # One independent fit per seed. Give each time horizon equal weight in the decision.
    def validation_score(name):
        return float(np.mean([row["mean_error_px"] for row in rows if row["model"] == name]))

    chosen = min(candidates, key=validation_score)
    selection = {
        "model": chosen,
        "model_kwargs": variants[chosen],
        "criterion": "smallest equally weighted mean of validation pixel error over horizons and seeds",
        "eligible_models": list(candidates),
        "scores_px": {n: validation_score(n) for n in variants},
        "seeds": cfg["seeds"],
        "horizons_s": horizons,
        "source_revision": cfg["source_revision"],
        "split_counts": {key: len(ids) for key, ids in dataset.splits.items()},
    }
    write_json(run_dir / "selection.json", selection)
    print(f"Frozen validation choice: {chosen}", flush=True)
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Select a readout on train and validation clips.")
    parser.add_argument("--config", default="configs/forecast_benchmark.yaml")
    print(run(parser.parse_args().config))
