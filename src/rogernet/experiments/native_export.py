# Export the trained ball networks and verify Swift's image-coordinate interface against a run.
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from rogernet.accel import ExplicitForward
from rogernet.config import outputs_root, project_root
from rogernet.models.features import Normalizer
from rogernet.models.rnn import GRUForecaster
from rogernet.models.transformer import TransformerForecaster

HORIZONS = (0.2, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0)
PREFIX_ROWS = 8


class NativeForecast(nn.Module):
    """From time-ordered [x, y, visible, time] rows to image-relative endpoint positions."""

    def __init__(self, model, norm, image_size):
        super().__init__()
        self.forecaster = (
            ExplicitForward(model, prefix_length=PREFIX_ROWS)
            if isinstance(model, TransformerForecaster)
            else model
        )
        self.use_image_position = norm.image_size_px is not None
        self.mask_image_position = norm.mask_image_position
        self.register_buffer("row_ids", torch.arange(PREFIX_ROWS, dtype=torch.float32))
        self.register_buffer("input_scale", torch.tensor(image_size) / torch.tensor(norm.pos_scale))
        self.register_buffer(
            "output_scale", torch.tensor(norm.target_scale) / torch.tensor(image_size)
        )

    def forward(self, observations):
        xy = observations[..., :2]
        seen = observations[..., 2]
        visible = seen > 0.5
        # Anchor on the latest visible row, even when the most recent mark was explicitly missing.
        latest = torch.amax(seen * self.row_ids, dim=-1, keepdim=True)
        anchor = (xy * (self.row_ids == latest).unsqueeze(-1)).sum(dim=1, keepdim=True)
        rel_xy = (xy - anchor) * self.input_scale * seen.unsqueeze(-1)
        parts = [rel_xy]
        if self.use_image_position:
            image_xy = (2 * anchor - 1) * seen.unsqueeze(-1)
            parts.append(torch.zeros_like(image_xy) if self.mask_image_position else image_xy)
        features = torch.cat([*parts, observations[..., 2:4]], dim=-1)
        return self.forecaster(features, visible) * self.output_scale + anchor


def export(run_dir: Path, output: Path, architecture: str = "transformer") -> None:

    run_dir = run_dir.resolve()
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    spec = config["window"]
    if (
        tuple(spec["horizons_s"]) != HORIZONS
        or spec["prefix_s"] != 1.0
        or spec["max_prefix_labels"] != PREFIX_ROWS
        or spec["min_visible"] != 2
        or config.get("racket_ablation")
        or config["train"]["backend"] != "torch"
    ):
        raise ValueError(
            "The app requires the ball-only seven-horizon PyTorch model and 1 s prefix."
        )
    provenance = json.loads((run_dir / "data" / "provenance.json").read_text())
    if provenance["source"] != "racketvision-tennis":
        raise ValueError("Expected a model trained on real RacketVision match observations.")
    training_source = "RacketVision human marks"
    height, width = provenance["image_shape_hw"]
    size = np.asarray([width, height], dtype=np.float32)
    norm = Normalizer(**json.loads((run_dir / "normalizer.json").read_text()))
    constructor, report_key, resource = {
        "transformer": (TransformerForecaster, "transformer", "LongForecast"),
        "gru": (GRUForecaster, "GRU", "GRUForecast"),
    }[architecture]
    model = constructor(
        len(HORIZONS),
        position_dims=2,
        input_features=norm.ball_features,
        **({"ball_features": norm.ball_features} if architecture == "transformer" else {}),
        **config["models"][architecture],
    )
    model.load_state_dict(
        torch.load(
            run_dir / "checkpoints" / f"{architecture}.pt", map_location="cpu", weights_only=True
        )
    )
    wrapped = NativeForecast(model.eval(), norm, (width, height)).eval()

    # Compare the exported model with saved, independently computed PyTorch results. Include
    # prefixes with explicit misses and left padding, as well as fully visible prefixes.
    with np.load(run_dir / "data" / "test_predictions.npz", allow_pickle=False) as data:
        rows = np.linspace(
            0, len(data["prefix_obs"]) - 1, min(100, len(data["prefix_obs"])), dtype=int
        )
        xy = np.nan_to_num(data["prefix_obs"][rows] / size)
        obs = np.concatenate(
            [xy, data["prefix_mask"][rows, :, None], data["prefix_t"][rows, :, None]], axis=-1
        ).astype(np.float32)
        reference_px = data[report_key][rows]

    write_native_model(
        wrapped, obs, reference_px, size, output, resource, training_source, architecture, run_dir
    )


def write_native_model(
    module,
    observations_numpy,
    reference_px_numpy,
    image_size_float_array,
    output_dir_path,
    stem,
    training_source,
    architecture,
    source_run_path,
    horizons=HORIZONS,
    metadata=None,
):
    """Compile a fixed-interface model, verify it on macOS, and publish its local artifacts."""
    import coremltools as ct

    wrapped, obs, reference_px = module.eval(), observations_numpy, reference_px_numpy
    size = np.asarray(image_size_float_array, dtype=np.float32)
    output, resource, run_dir = Path(output_dir_path), stem, source_run_path
    with torch.inference_mode():
        traced = torch.jit.trace(wrapped, torch.from_numpy(obs[:1]))
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="observations", shape=(1, PREFIX_ROWS, 4), dtype=np.float32)],
        outputs=[ct.TensorType(name="positions", dtype=np.float32)],
        compute_precision=ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.macOS14,
        convert_to="mlprogram",
        compute_units=ct.ComputeUnit.CPU_ONLY,
    )
    mlmodel.short_description = f"RogerNet ball forecasts trained on {training_source.lower()}."
    mlmodel.input_description["observations"] = (
        "Latest 8 marked rows [x/width, y/height, visible, seconds from cutoff]. Image origin is top left."
    )
    mlmodel.output_description["positions"] = (
        "Image-relative x,y endpoints. Leads in seconds are in horizons_s."
    )
    mlmodel.user_defined_metadata.update(
        horizons_s=json.dumps(horizons),
        training_source=training_source,
        architecture=architecture,
        protocol_version="rogernet.ball.v1",
    )
    if metadata:
        mlmodel.user_defined_metadata.update(metadata)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        package = stage / f"{resource}.mlpackage"
        mlmodel.save(str(package))
        # Reload after setting metadata so the *compiled* model also includes it.
        ready = ct.models.MLModel(str(package), compute_units=ct.ComputeUnit.CPU_ONLY)
        result = np.concatenate(
            [ready.predict({"observations": row[None]})["positions"] for row in obs]
        )
        error_px = float(np.abs(result * size - reference_px).max())
        if not np.isfinite(error_px) or error_px > 0.1:
            raise ValueError(f"Core ML differs from reference inference by {error_px} pixels")
        compiled = stage / f"{resource}.mlmodelc"
        shutil.copytree(ready.get_compiled_model_path(), compiled)
        check = stage / (
            "verification.json"
            if architecture == "transformer"
            else f"{architecture.lower()}_verification.json"
        )
        check.write_text(
            json.dumps(
                {
                    "source_run": str(run_dir),
                    "architecture": architecture,
                    "training_source": training_source,
                    "reference_windows": len(obs),
                    "core_ml_max_abs_coordinate_error_px": error_px,
                    "image_size": size.tolist(),
                    "horizons_s": horizons,
                    **({"model_metadata": metadata} if metadata else {}),
                    "example_input": obs[0].tolist(),
                    "example_output": (reference_px[0] / size).tolist(),
                },
                indent=2,
            )
            + "\n"
        )
        for source in (package, compiled, check):
            destination = output / source.name
            if destination.exists():
                destination.rename(stage / ("previous_" + source.name))
            source.replace(destination)
    print(
        f"{output}: verified {len(obs)} prefixes, maximum coordinate difference {error_px:.5f} px."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, default=project_root() / "runs" / "m2_racketvision_long" / "latest"
    )
    parser.add_argument("--output", type=Path, default=outputs_root() / "native-model")
    parser.add_argument("--model", choices=["transformer", "gru"], default="transformer")
    args = parser.parse_args()
    export(args.run, args.output, args.model)
