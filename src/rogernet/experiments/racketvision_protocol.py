# Shared inputs, scoring horizons and training backends for RacketVision experiments.

from __future__ import annotations

import os
from functools import partial

import numpy as np
import torch

from rogernet.models.features import Normalizer
from rogernet.models.rnn import GRUForecaster
from rogernet.models.transformer import TransformerForecaster
from rogernet.training.train import TrainConfig, pick_device, predict_positions, train_model

MODELS = {"GRU": GRUForecaster, "transformer": TransformerForecaster}


def windows_with_targets(windows: dict) -> dict:
    has_target = windows["future_mask"].any(axis=1)
    return {name: values[has_target] for name, values in windows.items()}


def prediction_inputs(windows: dict, horizons: np.ndarray) -> dict:
    # Label availability and label timestamps must not change a model's forecast.
    prefix = {key: windows[key] for key in ("prefix_obs", "prefix_mask", "prefix_t")}
    return {
        **prefix,
        "future_t": np.broadcast_to(horizons, (len(prefix["prefix_obs"]), len(horizons))),
    }


def training_backend(cfg: TrainConfig, norm: Normalizer):
    if cfg.backend == "mlx":
        os.environ["MLX_ENABLE_TF32"] = "1" if cfg.mlx_tf32 else "0"
        import mlx.core as mx

        from rogernet.training import train_mlx

        if cfg.device != "auto":
            devices = {"cpu": mx.cpu, "mps": mx.gpu, "gpu": mx.gpu}
            mx.set_default_device(devices[cfg.device])
        return (
            train_mlx.BUILDERS,
            train_mlx.train_model,
            mx.random.seed,
            partial(train_mlx.predict_positions, norm=norm),
        )
    if cfg.backend == "torch":
        return (
            MODELS,
            train_model,
            torch.manual_seed,
            partial(predict_positions, norm=norm, device=pick_device(cfg.device)),
        )
    raise ValueError(f"Unknown training backend {cfg.backend!r}")
