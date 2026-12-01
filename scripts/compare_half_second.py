# Verify two frozen half-second checkpoints on validation, then compare their held-out forecasts.
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from rogernet.config import load_yaml
from rogernet.data.racketvision import RacketVisionSpec, load_racketvision
from rogernet.evaluation.metrics import cluster_bootstrap_mean
from rogernet.experiments.half_second import HORIZON_S, forecast_inputs
from rogernet.experiments.racketvision_protocol import windows_with_targets
from rogernet.models.features import Normalizer
from rogernet.models.transformer import TransformerForecaster


def load_run(directory, original_norm):
    summary = json.loads((directory / "training_summary.json").read_text())
    if summary.get("horizons_s", [HORIZON_S]) != [HORIZON_S]:
        raise ValueError(f"{directory} must contain a half-second specialist checkpoint")
    saved = directory / "normalizer.json"
    if saved.exists():
        norm = Normalizer(**json.loads(saved.read_text()))
        if norm.as_dict() != original_norm.as_dict():
            raise ValueError(
                f"{directory} uses a different normalizer from the original training split"
            )
    # Early specialist runs used this architecture before saving it in training_summary.json.
    kwargs = summary.get(
        "model_kwargs",
        {
            "d_model": 48,
            "heads": 4,
            "layers": 2,
            "ff": 96,
            "dropout": 0.08,
            "input_features": 24,
            "position_dims": 2,
        },
    )
    model = TransformerForecaster(1, **kwargs)
    path = directory / "checkpoints" / "transformer.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    info = {
        "run": directory.name,
        "selected_epoch": summary["best_epoch"] + 1,
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "recorded_validation_mse": summary["best_val_loss"],
    }
    return model, info


@torch.inference_mode()
def score_split(windows, horizon, norm, runs):
    prefix = {key: v for key, v in windows.items() if key.startswith("prefix_")}
    inputs = forecast_inputs(prefix, norm)
    # The same predictions cover every eligible cutoff before either model sees the scoring mask.
    predictions = [model(inputs["x"], inputs["mask"])[:, 0].double().numpy() for model, _ in runs]
    mask = windows["future_mask"][:, horizon]
    matches = windows["match_id"][mask]
    scale = np.asarray(norm.target_scale)
    truth = windows["future_true"][mask, horizon]
    errors = []
    for displacement in predictions:
        pixels = inputs["anchor"].numpy()[mask] + displacement[mask] * scale
        residual = pixels - truth
        errors.append(
            {
                "normalized_mse": np.square(residual / scale).mean(axis=1),
                "mean_miss_px": np.linalg.norm(residual, axis=1),
            }
        )
    counts = {"eligible": len(mask), "scored": len(matches), "match_ids": len(np.unique(matches))}
    return errors, matches, counts


def compare(first, second):
    torch.set_num_threads(2)
    config = load_yaml("configs/m2_racketvision_long.yaml")
    spec = RacketVisionSpec(**config["window"], include_racket=True)
    dataset = load_racketvision(spec)
    norm = Normalizer.fit(
        windows_with_targets(dataset.windows["train"]), spec.prefix_s, include_racket=True
    )
    norm.image_size_px = list(reversed(dataset.image_shape))
    runs = [load_run(path, norm) for path in (first, second)]
    horizon = spec.horizons_s.index(HORIZON_S)
    result = {
        "horizon_s": HORIZON_S,
        "revision": dataset.provenance["revision"],
        "target_scale_px": norm.target_scale,
        "inference": "single CPU forward pass",
        "run_a": runs[0][1],
        "run_b": runs[1][1],
    }
    for split in ("val", "test"):
        errors, matches, counts = score_split(dataset.windows[split], horizon, norm, runs)
        result[split] = counts
        for (_, info), values in zip(runs, errors, strict=True):
            info[split] = {key: float(rows.mean()) for key, rows in values.items()}
            if split == "val" and not math.isclose(
                info[split]["normalized_mse"],
                info["recorded_validation_mse"],
                rel_tol=0,
                abs_tol=1e-6,
            ):
                raise ValueError(
                    f"Validation score mismatch for {info['run']}: measured "
                    f"{info[split]['normalized_mse']} vs recorded {info['recorded_validation_mse']}"
                )
        if split == "test":
            paired = {
                "direction": "run_b minus run_a",
                "method": "paired whole-match percentile bootstrap",
                "draws": 50_000,
                "seed": 42,
            }
            for key in errors[0]:
                difference = errors[1][key] - errors[0][key]
                delta, low, high = cluster_bootstrap_mean(
                    difference, matches, n_boot=50_000, seed=42
                )
                by_match = np.array(
                    [difference[matches == group].mean() for group in np.unique(matches)]
                )
                paired[key] = {
                    "delta": delta,
                    "ci95": [low, high],
                    "matches_favor_run_a": int((by_match > 0).sum()),
                    "matches_favor_run_b": int((by_match < 0).sum()),
                }
            result["paired_test"] = paired
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__ or "Compare two half-second checkpoint directories"
    )
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    parser.add_argument("--output", type=Path, help="Save the aggregate JSON report")
    args = parser.parse_args()
    text = json.dumps(compare(args.run_a, args.run_b), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)
