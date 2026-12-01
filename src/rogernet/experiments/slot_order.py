# Test whether chronological row slots help the original ball forecasters on validation clips.
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from rogernet.config import load_yaml, project_root
from rogernet.data.racketvision import RacketVisionSpec, load_racketvision
from rogernet.evaluation.metrics import cluster_bootstrap_mean, step_errors
from rogernet.experiments.forecast_benchmark import builders_for
from rogernet.experiments.racketvision_protocol import windows_with_targets
from rogernet.models.features import Normalizer, to_tensors
from rogernet.run_io import write_csv
from rogernet.training.train import TrainConfig

# The permutation streams are independent of the three optimizer/weight seeds.
PERMUTATION_SEEDS = {"train": 31083, "val": 31084}


def permute_visible(data, seed):
    """Permute complete visible rows after anchoring. Padding, labels and anchors stay in place."""
    x, mask = data["x"], data["mask"]
    rng = np.random.default_rng(seed)
    order = np.tile(np.arange(mask.shape[1]), (len(mask), 1))
    for order_row, visible in zip(order, mask.numpy(), strict=True):
        slots = np.flatnonzero(visible)
        order_row[slots] = rng.permutation(slots)
    indices = torch.from_numpy(order).unsqueeze(-1).expand_as(x)
    return {**data, "x": x.gather(1, indices)}


def hide_time(data, *, visible):
    """Replace one time channel only. A visible row gets the window midpoint, a hidden row the padding time."""
    x = data["x"].clone()
    selected = data["mask"] if visible else ~data["mask"]
    x[..., -1][selected] = -0.5 if visible else -1.0
    return {**data, "x": x}


def summaries(predictions, val, cfg):
    reference = {"RogerNet": "RogerNet/ordered", "TSMixer": "TSMixer/ordered"}
    # Score each seed's predictions separately before combining distances.
    errors = {k: step_errors(v, val["future_true"]) for k, v in predictions.items()}
    rows, by_seed, differences = [], [], []
    seeds = cfg["seeds"]
    for condition in sorted({name for name, _ in errors}):
        model = condition.split("/")[0]
        for j, horizon in enumerate(cfg["window"]["horizons_s"]):
            keep = val["future_mask"][:, j]
            groups = val["match_id"][keep]
            shared = {
                "condition": condition,
                "horizon_s": horizon,
                "targets": int(keep.sum()),
                "groups": len(np.unique(groups)),
            }
            dists = np.stack([errors[condition, s][keep, j] for s in seeds])
            shifts = np.stack(
                [
                    step_errors(predictions[condition, s], predictions[reference[model], s])[
                        keep, j
                    ]
                    for s in seeds
                ]
            )
            for s, distances in zip(seeds, dists, strict=True):
                by_seed.append(dict(**shared, seed=s, mean_error_px=distances.mean()))
            rows.append(
                dict(
                    **shared,
                    mean_error_px=dists.mean(),
                    mean_movement_px=shifts.mean(),
                    max_movement_px=shifts.max(),
                )
            )
            refs = [reference[model]]
            if condition in ("TSMixer/ordered", "TSMixer/retrained_shuffled"):
                refs.append(reference["RogerNet"])
            for ref in refs:
                if ref == condition:
                    continue
                delta = dists.mean(0) - np.mean([errors[ref, s][keep, j] for s in seeds], axis=0)
                mean, low, high = cluster_bootstrap_mean(
                    delta, groups, n_boot=cfg["bootstrap"]["draws"], seed=cfg["bootstrap"]["seed"]
                )
                differences.append(
                    dict(
                        **shared,
                        comparison=ref,
                        error_change_px=mean,
                        ci_low_px=low,
                        ci_high_px=high,
                    )
                )
    return rows, by_seed, differences


def turn_groups(val, predictions, cfg):
    """Classify a prefix using only the last two observed displacements in the image."""
    category = []
    for positions, mask in zip(val["prefix_obs"], val["prefix_mask"], strict=True):
        points = positions[mask][-3:]
        if len(points) < 3:
            category.append("fewer_than_three")
            continue
        first, second = np.diff(points, axis=0)
        if (first == 0).all() or (second == 0).all():
            category.append("zero_length_step")
        elif first @ second < 0:
            category.append("turn_over_90_degrees")
        else:
            category.append("turn_up_to_90_degrees")
    category = np.asarray(category)
    means = {
        method: np.mean(
            [
                step_errors(predictions[f"{method}/ordered", seed], val["future_true"])
                for seed in cfg["seeds"]
            ],
            axis=0,
        )
        for method in ("RogerNet", "TSMixer")
    }
    rows = []
    for name in np.unique(category):
        for j, horizon in enumerate(cfg["window"]["horizons_s"]):
            keep = (category == name) & val["future_mask"][:, j]
            if not keep.any():
                continue
            groups = val["match_id"][keep]
            a, b = (means[method][keep, j] for method in ("RogerNet", "TSMixer"))
            mean, low, high = cluster_bootstrap_mean(
                b - a, groups, n_boot=cfg["bootstrap"]["draws"], seed=cfg["bootstrap"]["seed"]
            )
            rows.append(
                {
                    "prefix": name,
                    "horizon_s": horizon,
                    "n_targets": len(groups),
                    "n_groups": len(np.unique(groups)),
                    "rogernet_px": a.mean(),
                    "tsmixer_px": b.mean(),
                    "tsmixer_minus_rogernet_px": mean,
                    "ci_low_px": low,
                    "ci_high_px": high,
                }
            )
    return rows


def run(original: Path, output: Path):
    cfg = load_yaml(original / "config.yaml")
    if cfg["train"]["backend"] != "mlx":
        raise ValueError("This experiment needs saved MLX checkpoints")
    v1 = "RogerNet v1" if "RogerNet v1" in cfg["models"] else "RogerNet"
    spec = RacketVisionSpec(**cfg["window"])
    print("Reading only training and validation windows", flush=True)
    data = load_racketvision(spec, splits=("train", "val"))
    if data.provenance["revision"] != cfg["source_revision"]:
        raise ValueError("RacketVision data revision differs from the original run")
    with (original / "training.csv").open() as handle:
        old_runs = {(r["method"], int(r["seed"])): r for r in csv.DictReader(handle)}
    norm = Normalizer(**json.loads((original / "normalizer.json").read_text()))
    train = windows_with_targets(data.windows["train"])
    val = windows_with_targets(data.windows["val"])
    # Catch changes to preprocessing or window selection before attributing any gap to the models.
    if Normalizer.fit(train, spec.prefix_s).as_dict() != norm.as_dict():
        raise ValueError("Recomputed training normalizer differs from saved normalizer")
    valid = to_tensors(val, norm)
    shuffled_train = permute_visible(to_tensors(train, norm), PERMUTATION_SEEDS["train"])
    variants = {
        "ordered": valid,
        "shuffled": permute_visible(valid, PERMUTATION_SEEDS["val"]),
        "hide_visible_time": hide_time(valid, visible=True),
        "hide_missing_time": hide_time(valid, visible=False),
    }
    inputs = {
        name: {key: tensor[key] for key in ("x", "mask", "anchor")}
        for name, tensor in variants.items()
    }
    settings = TrainConfig(**cfg["train"])
    builders, fit, seed_model, predict = builders_for(settings, norm)
    n, slots, channels = valid["x"].shape
    print(f"{len(train['t0'])} training windows and {n} validation windows", flush=True)
    predictions, fits = {}, []
    output.mkdir(parents=True, exist_ok=False)
    for seed in cfg["seeds"]:
        for method in ("RogerNet", "TSMixer"):
            saved_name = v1 if method == "RogerNet" else method
            options = dict(cfg["models"][saved_name], input_features=channels, position_dims=2)
            if method == "TSMixer":
                options["prefix_steps"] = slots
            seed_model(seed)
            model = builders[method](len(spec.horizons_s), **options)
            model.load_weights(str(original / f"seed{seed}/checkpoints/{saved_name}.safetensors"))
            model.eval()
            for name, prefix in inputs.items():
                predictions[f"{method}/{name}", seed] = predict(model, prefix)
            ordered = predictions[f"{method}/ordered", seed]
            residuals = (ordered - val["future_true"]) / norm.target_scale
            mse = np.square(residuals[val["future_mask"]]).mean()
            if not np.isclose(mse, float(old_runs[saved_name, seed]["best_val_loss"]), atol=5e-6):
                raise ValueError(
                    f"{method} seed {seed} no longer matches its logged validation loss"
                )
        # Same builder, parameter initialization, batch order, optimizer and stopping rule as the
        # ordered control. Train once per seed on the same fixed permutation of each visible prefix.
        seed_model(seed)
        mixer = builders["TSMixer"](
            len(spec.horizons_s),
            **cfg["models"]["TSMixer"],
            prefix_steps=slots,
            input_features=channels,
            position_dims=2,
        )
        seed_dir = output / f"seed{seed}"
        seed_dir.mkdir()
        info = fit(mixer, shuffled_train, variants["shuffled"], settings, seed_dir, "TSMixer", seed)
        mixer.eval()
        predictions["TSMixer/retrained_shuffled", seed] = predict(mixer, inputs["shuffled"])
        fits.append(
            {
                "seed": seed,
                "parameters": info["params"],
                "best_epoch": info["best_epoch"] + 1,
                "epochs_run": info["epochs_run"],
                "best_val_loss": info["best_val_loss"],
                "steps": info["steps"],
                "seconds": info["seconds"],
            }
        )
        print(f"Seed {seed} finished after {info['epochs_run']} epochs", flush=True)
    if not all(np.isfinite(v).all() for v in predictions.values()):
        raise FloatingPointError("Non-finite forecast in order study")
    scores, seed_scores, paired = summaries(predictions, val, cfg)
    write_csv(output / "turns.csv", turn_groups(val, predictions, cfg))
    for name, rows in (
        ("validation", scores),
        ("per_seed", seed_scores),
        ("paired", paired),
        ("shuffled_training", fits),
    ):
        write_csv(output / f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Diagnose chronological slots in the original benchmark."
    )
    parser.add_argument("--run", type=Path, required=True, help="Saved MLX benchmark run directory")
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root() / "runs/slot_order" / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
    )
    args = parser.parse_args()
    run(args.run.resolve(), args.output)
    print(args.output)
