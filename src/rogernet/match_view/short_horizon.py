# Load a trained match transformer or GRU and forecast the ball from past marks.

from __future__ import annotations

import json
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import yaml

from rogernet.config import project_root
from rogernet.data.racketvision import RACKET_KEYPOINTS, RacketVisionSpec
from rogernet.models.features import Normalizer, prefix_tensors

HORIZON_S = 0.2


@dataclass(frozen=True)
class ShortHorizon:
    checkpoint: Path
    image_size: tuple[int, int]
    spec: RacketVisionSpec
    norm: Normalizer
    _backend_predict: Callable[[dict], np.ndarray]

    def predict(
        self,
        cutoff_s: float,
        ball_samples,
        image_size: tuple[int, int],
        *,
        scene_start_s: float = 0.0,
        horizon_s: float = HORIZON_S,
    ) -> np.ndarray | None:
        """Return one selected forecast in normalized image coordinates."""
        if horizon_s not in self.spec.horizons_s:
            raise ValueError(f"Choose a horizon from {self.spec.horizons_s} seconds")
        forecast = self.predict_all(cutoff_s, ball_samples, image_size, scene_start_s=scene_start_s)
        return None if forecast is None else forecast[self.spec.horizons_s.index(horizon_s)]

    def predict_all(
        self,
        cutoff_s: float,
        ball_samples,
        image_size: tuple[int, int],
        *,
        scene_start_s: float = 0.0,
    ) -> np.ndarray | None:
        """Return one normalized xy per configured horizon, using only rows through cutoff."""
        if tuple(image_size) != self.image_size or cutoff_s - scene_start_s < self.spec.prefix_s:
            return None
        samples = np.asarray(ball_samples, dtype=float)
        if samples.size == 0:
            return None
        # Use the same sparse annotation rows, left padding and rounded PTS tolerance as M2.
        earliest = max(scene_start_s, cutoff_s - self.spec.prefix_s - 1e-5)
        rows = samples[(samples[:, 0] >= earliest) & (samples[:, 0] <= cutoff_s)]
        length = self.spec.max_prefix_labels
        rows = rows[-length:]
        if not len(rows):
            return None
        visible = np.all((rows[:, 1:] >= 0) & (rows[:, 1:] <= 1), axis=1)
        if visible.sum() < self.spec.min_visible:
            return None
        times = np.full((1, length), -self.spec.prefix_s)
        xy = np.full((1, length, 2), np.nan, dtype=np.float32)
        times[0, -len(rows) :] = rows[:, 0] - cutoff_s
        xy[0, -len(rows) :] = np.where(visible[:, None], rows[:, 1:] * self.image_size, np.nan)
        window = {"prefix_obs": xy, "prefix_mask": np.isfinite(xy).all(axis=-1), "prefix_t": times}
        if self.norm.racket_scale is not None:
            # This reader selects the ball-only control from a matched racket experiment.
            shape = (1, length, len(RACKET_KEYPOINTS))
            window["prefix_racket"] = np.zeros((*shape, 2))
            window["prefix_racket_mask"] = np.zeros(shape, dtype=bool)
        inputs = prefix_tensors(window, self.norm)
        forecast = self._backend_predict(inputs)
        return forecast[0] / self.image_size


def load_short_horizon(
    run_dir: Path | None = None, *, seed: int | None = None, network: str = "transformer"
) -> ShortHorizon | None:
    """Load a ball-only RacketVision transformer or GRU with its training-time scaling."""
    if network not in {"transformer", "gru"}:
        raise ValueError(f"Unknown short-horizon network: {network}")
    if run_dir is None:
        runs = project_root() / "runs"
        candidates = (runs / "m2_racketvision_position_observed", runs / "m2_racketvision")
        run_dir = next((p / "latest" for p in candidates if (p / "latest").is_dir()), None)
        if run_dir is None:
            return None
    run_dir = Path(run_dir).resolve()
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    if config.get("experiment") == "forecast_benchmark":
        seed = config["seeds"][0] if seed is None else seed
        if seed not in config["seeds"]:
            raise ValueError(f"Choose a benchmark seed from {config['seeds']}")
        protocol = json.loads((run_dir / "protocol.json").read_text())
        if protocol["source_revision"] != config["source_revision"]:
            raise ValueError("The benchmark data revision differs from its saved configuration")
        height, width = protocol["image_height_width"]
        key = "RogerNet" if network == "transformer" else "GRU"
        checkpoint_stem = run_dir / f"seed{seed}" / "checkpoints" / key
        settings = config["models"][key]
    else:
        if seed is not None and seed != config.get("seed"):
            raise ValueError("This run contains only its original training seed")
        provenance = json.loads((run_dir / "data" / "provenance.json").read_text())
        if provenance["source"] != "racketvision-tennis":
            raise ValueError(f"Expected a RacketVision run in {run_dir}")
        height, width = provenance["image_shape_hw"]
        checkpoint_stem = run_dir / "checkpoints" / network
        settings = config["models"][network]
    spec = RacketVisionSpec(**config["window"])
    if HORIZON_S not in spec.horizons_s:
        raise ValueError(f"Expected a RacketVision run with a +0.2 s output in {run_dir}")
    norm = Normalizer(**json.loads((run_dir / "normalizer.json").read_text()))
    width_in = norm.ball_features + (3 * len(RACKET_KEYPOINTS) if norm.racket_scale else 0)
    kwargs = dict(position_dims=2, input_features=width_in, **settings)
    backend = config["train"]["backend"]
    if backend == "torch":
        import torch

        from rogernet.models.rnn import GRUForecaster
        from rogernet.models.transformer import TransformerForecaster
        from rogernet.training.train import predict_positions

        checkpoint = checkpoint_stem.with_suffix(".pt")
        constructor = TransformerForecaster if network == "transformer" else GRUForecaster
        model = constructor(len(spec.horizons_s), **kwargs)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        predict = partial(predict_positions, model, norm=norm, device=torch.device("cpu"))
    elif backend == "mlx":
        try:
            from rogernet.models.mlx_models import MLXGRUForecaster, MLXTransformerForecaster
            from rogernet.training.train_mlx import predict_positions
        except ImportError as error:
            warnings.warn(
                f"MLX unavailable, short-horizon forecast uses recent velocity: {error}",
                stacklevel=2,
            )
            return None

        checkpoint = checkpoint_stem.with_suffix(".safetensors")
        constructor = MLXTransformerForecaster if network == "transformer" else MLXGRUForecaster
        model = constructor(len(spec.horizons_s), **kwargs)
        model.load_weights(str(checkpoint))
        model.eval()
        predict = partial(predict_positions, model, norm=norm)
    else:
        raise ValueError(f"Unsupported RacketVision checkpoint backend: {backend!r}")
    return ShortHorizon(checkpoint, (width, height), spec, norm, predict)
