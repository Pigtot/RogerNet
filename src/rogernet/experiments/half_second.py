# Prepare causal ball and racket inputs for the half-second RacketVision Transformer.

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from rogernet.acquisition.inventory import sha256_file
from rogernet.config import load_yaml
from rogernet.data.racketvision import RacketVisionSpec, load_racketvision
from rogernet.experiments.racketvision_protocol import windows_with_targets
from rogernet.models.features import Normalizer, prefix_tensors, to_tensors
from rogernet.models.transformer import TransformerForecaster
from rogernet.training.train import TrainConfig, train_model

HORIZON_S = 0.5
SEED = 42


def _velocities(windows: dict, norm: Normalizer) -> torch.Tensor:
    """Each visible token uses the preceding visible ball mark within this prefix."""
    mask = windows["prefix_mask"]
    times = windows["prefix_t"]
    positions = np.nan_to_num(windows["prefix_obs"]) / norm.target_scale
    velocity = np.zeros_like(positions)
    intervals = np.zeros(mask.shape)
    previous = np.zeros(len(mask), dtype=int)
    seen = np.zeros(len(mask), dtype=bool)
    rows = np.arange(len(mask))
    for step in range(mask.shape[1]):
        gap = times[:, step] - times[rows, previous]
        valid = mask[:, step] & seen & (gap > 0)
        intervals[valid, step] = gap[valid]
        displacement = positions[valid, step] - positions[rows[valid], previous[valid]]
        velocity[valid, step] = displacement / gap[valid, None]
        previous[mask[:, step]] = step
        seen |= mask[:, step]
    channels = np.concatenate((velocity.clip(-14, 14) / 4, intervals[:, :, None]), axis=-1)
    return torch.tensor(channels, dtype=torch.float32)


def forecast_inputs(windows: dict, norm: Normalizer) -> dict:
    """Build model inputs from prefix-only arrays, including the last visible position."""
    tensors = prefix_tensors(windows, norm)
    tensors["x"] = torch.cat((tensors["x"], _velocities(windows, norm)), dim=-1)
    return tensors


def _supervised(windows: dict, norm: Normalizer, horizon: int) -> dict:
    tensors = to_tensors(windows, norm)
    tensors["x"] = torch.cat((tensors["x"], _velocities(windows, norm)), dim=-1)
    return {
        "x": tensors["x"],
        "mask": tensors["mask"],
        "y": tensors["y"][:, horizon : horizon + 1],
        "y_mask": tensors["y_mask"][:, horizon : horizon + 1],
    }


def prepare(window_config: dict, training_stride_s: float = 0.065):
    # The original seven-horizon training split defines units. Its validation
    # cutoffs and manual marks stay fixed when specializing the training objective.
    base = RacketVisionSpec(**window_config, include_racket=True)
    original = load_racketvision(base)
    norm = Normalizer.fit(
        windows_with_targets(original.windows["train"]), base.prefix_s, include_racket=True
    )
    norm.image_size_px = list(reversed(original.image_shape))
    val = _supervised(
        windows_with_targets(original.windows["val"]), norm, base.horizons_s.index(HORIZON_S)
    )
    # A half-second training target permits examples closer to the end of a rally.
    dense = load_racketvision(replace(base, horizons_s=(HORIZON_S,), stride_s=training_stride_s))
    train = _supervised(windows_with_targets(dense.windows["train"]), norm, 0)
    # Reflect horizontal ball displacement, screen position, five racket points and ball velocity.
    horizontal = [0, 2, *range(norm.ball_features, train["x"].shape[-1] - 3, 3), -3]
    reflected = train["x"].clone()
    reflected[..., horizontal] *= -1
    train = {
        "x": torch.cat((train["x"], reflected)),
        "y": torch.cat((train["y"], train["y"] * torch.tensor([-1.0, 1.0]))),
        **{k: torch.cat((train[k], train[k])) for k in ("mask", "y_mask")},
    }
    model_kwargs = {
        "d_model": 48,
        "heads": 4,
        "layers": 2,
        "ff": 96,
        "dropout": 0.08,
        "position_dims": 2,
        "input_features": train["x"].shape[-1],
    }
    settings = TrainConfig(epochs=120, patience=16, batch_size=192, lr=0.0005, device="cpu")
    return train, val, norm, model_kwargs, settings


def train_playback_specialist(run_dir: Path) -> None:
    """Fit the half-second Transformer using the ball-only input available in the Mac app."""
    run_dir.mkdir(parents=True, exist_ok=False)
    config = load_yaml("configs/m2_racketvision_long.yaml")["window"]
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    train, val, norm, kwargs, settings = prepare(config)
    # The five ordered racket points each contribute x, y and a visibility bit.
    # Mask these identically for every epoch and for validation checkpoint selection.
    for split in (train, val):
        split["x"][..., norm.ball_features : -3] = 0
    network = TransformerForecaster(1, **kwargs)
    result = train_model(network, train, val, settings, run_dir, "transformer", SEED)
    dataset = load_racketvision(RacketVisionSpec(**config, include_racket=True))
    result.update(
        arm="no_racket",
        model_kwargs=kwargs,
        val_mse=result["best_val_loss"],
        revision=dataset.provenance["revision"],
        sha256=sha256_file(run_dir / "checkpoints/transformer.pt"),
    )
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (run_dir / "normalizer.json").write_text(json.dumps(norm.as_dict(), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=train_playback_specialist.__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    train_playback_specialist(parser.parse_args().output)
