# Load the trained RacketVision ball transformer and query its 0.2-second forecast.

from __future__ import annotations

import json
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
import yaml

from rogernet.config import project_root
from rogernet.data.racketvision import RacketVisionSpec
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
    ) -> np.ndarray | None:
        """Forecast normalized image xy using annotated (time_s, x, y) rows through cutoff."""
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
        inputs = prefix_tensors(
            {"prefix_obs": xy, "prefix_mask": np.isfinite(xy).all(axis=-1), "prefix_t": times},
            self.norm,
        )
        forecast = self._backend_predict(inputs)
        return forecast[0, self.spec.horizons_s.index(HORIZON_S)] / self.image_size


def load_short_horizon(run_dir: Path | None = None) -> ShortHorizon | None:
    """Load the saved ball-only transformer. A missing default run permits the velocity fallback."""
    if run_dir is None:
        run_dir = project_root() / "runs" / "m2_racketvision" / "latest"
        if not run_dir.is_dir():
            return None
    run_dir = Path(run_dir).resolve()
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    provenance = json.loads((run_dir / "data" / "provenance.json").read_text())
    spec = RacketVisionSpec(**config["window"])
    if provenance["source"] != "racketvision-tennis" or HORIZON_S not in spec.horizons_s:
        raise ValueError(f"Expected a RacketVision run with a +0.2 s output in {run_dir}")
    height, width = provenance["image_shape_hw"]
    saved_norm = Normalizer(**json.loads((run_dir / "normalizer.json").read_text()))
    # A racket-ablation run also saves the ball-only transformer with these same ball scales.
    norm = replace(saved_norm, racket_scale=None)
    kwargs = dict(position_dims=2, **config["models"]["transformer"])
    backend = config["train"]["backend"]
    if backend == "torch":
        import torch

        from rogernet.models.transformer import TransformerForecaster
        from rogernet.training.train import predict_positions

        checkpoint = run_dir / "checkpoints" / "transformer.pt"
        model = TransformerForecaster(len(spec.horizons_s), **kwargs)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        predict = partial(predict_positions, model, norm=norm, device=torch.device("cpu"))
    elif backend == "mlx":
        try:
            from rogernet.models.mlx_models import MLXTransformerForecaster
            from rogernet.training.train_mlx import predict_positions
        except ImportError as error:
            warnings.warn(
                f"MLX unavailable, short-horizon forecast uses recent velocity: {error}",
                stacklevel=2,
            )
            return None

        checkpoint = run_dir / "checkpoints" / "transformer.safetensors"
        model = MLXTransformerForecaster(len(spec.horizons_s), **kwargs)
        model.load_weights(str(checkpoint))
        model.eval()
        predict = partial(predict_positions, model, norm=norm)
    else:
        raise ValueError(f"Unsupported RacketVision checkpoint backend: {backend!r}")
    return ShortHorizon(checkpoint, (width, height), spec, norm, predict)
