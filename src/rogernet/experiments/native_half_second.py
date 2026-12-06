# Export the frozen half-second specialist with the racket-missing input used in match playback.

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rogernet.accel import ExplicitForward
from rogernet.acquisition.inventory import sha256_file
from rogernet.config import load_yaml, outputs_root, project_root
from rogernet.data.racketvision import RacketVisionSpec, load_racketvision
from rogernet.experiments.half_second import forecast_inputs
from rogernet.experiments.native_export import PREFIX_ROWS, NativeForecast, write_native_model
from rogernet.models.features import Normalizer
from rogernet.models.transformer import TransformerForecaster


class MissingRacketSpecialist(nn.Module):
    """Reproduce the specialist's 24 channels from the ball marks available in the app."""

    def __init__(self, model: TransformerForecaster, norm: Normalizer):
        super().__init__()
        self.transformer = ExplicitForward(model, prefix_length=PREFIX_ROWS)
        self.register_buffer(
            "velocity_scale", torch.tensor(norm.pos_scale) / torch.tensor(norm.target_scale)
        )

    def forward(self, base, visible):
        # Relative positions share the same anchor, which cancels when we take their difference.
        positions = base[..., :2] * self.velocity_scale
        times = base[..., 5:6]
        previous_xy = torch.zeros_like(positions[:, 0])
        previous_time = torch.zeros_like(times[:, 0])
        seen = torch.zeros_like(visible[:, :1])
        velocity_rows = []
        for i in range(PREFIX_ROWS):
            current = visible[:, i : i + 1]
            gap = times[:, i] - previous_time
            valid = torch.logical_and(torch.logical_and(current, seen), gap > 0)
            dt = torch.where(valid, gap, torch.zeros_like(gap))
            velocity = (positions[:, i] - previous_xy) / torch.where(
                valid, gap, torch.ones_like(gap)
            )
            velocity = torch.where(valid, velocity.clamp(-14, 14) / 4, torch.zeros_like(velocity))
            velocity_rows.append(torch.cat((velocity, dt), dim=-1))
            previous_xy = torch.where(current, positions[:, i], previous_xy)
            previous_time = torch.where(current, times[:, i], previous_time)
            seen = torch.logical_or(seen, current)
        # Five racket keypoints, each encoded as [dx, dy, visible], are all missing.
        racket = torch.zeros_like(base[..., :1]).expand(-1, -1, 15)
        x = torch.cat((base, racket, torch.stack(velocity_rows, dim=1)), dim=-1)
        return self.transformer(x, visible)


def export(run_dir: Path, output: Path) -> None:
    tuned = (run_dir / "candidate.pt").is_file()
    checkpoint = run_dir / "candidate.pt" if tuned else run_dir / "checkpoints" / "transformer.pt"
    legacy = run_dir / "single_pass_verification.json"
    ball_only = tuned or not legacy.is_file()
    if tuned:
        protocol = json.loads((run_dir / "protocol.json").read_text())
        selection = json.loads((run_dir / "selection.json").read_text())
        scores = json.loads((run_dir / "results.json").read_text())
        if (
            protocol["layers_updated"] != ["head.weight", "head.bias"]
            or protocol["horizon_s"] != 0.5
        ):
            raise ValueError("Expected the ball-only half-second tuning protocol.")
        verified = {
            "arm": "no_racket",
            "sha256": selection["checkpoint_sha256"],
            "revision": protocol["revision"],
            "val_px": scores["val"]["tuned_px"],
        }
    else:
        verified = json.loads((run_dir / "result.json" if ball_only else legacy).read_text())
    if ball_only and verified["arm"] != "no_racket":
        raise ValueError("Expected a specialist trained with all racket channels masked.")
    digest = sha256_file(checkpoint)
    if digest != verified["sha256" if ball_only else "checkpoint_sha256"]:
        raise ValueError("The trained checkpoint differs from its evaluation record.")
    norm = Normalizer(**json.loads((run_dir / "normalizer.json").read_text()))
    spec = RacketVisionSpec(
        **load_yaml("configs/m2_racketvision_long.yaml")["window"], include_racket=True
    )
    data = load_racketvision(spec)
    if (
        data.provenance["revision"] != verified["revision"]
        or spec.prefix_s != 1
        or spec.max_prefix_labels != PREFIX_ROWS
        or norm.image_size_px != list(reversed(data.image_shape))
    ):
        raise ValueError(
            "Dataset, image size or input window differs from the verified specialist."
        )
    model = TransformerForecaster(
        1, d_model=48, heads=4, layers=2, ff=96, dropout=0.08, input_features=24, position_dims=2
    ).eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    h = spec.horizons_s.index(0.5)
    scale = np.array(norm.target_scale)
    size = np.array(norm.image_size_px, dtype=np.float32)
    scores = {}
    for split in ("val", "test"):
        w = data.windows[split]
        selected = w["future_mask"][:, h]
        t = forecast_inputs(w, norm)
        anchor = t["anchor"].numpy()[:, None, :]
        scores[split] = {"eligible": len(selected), "scored": int(selected.sum())}
        conditions = (
            ("all_racket_missing",) if ball_only else ("available_racket", "all_racket_missing")
        )
        for condition in conditions:
            if condition == "all_racket_missing":
                t = forecast_inputs(
                    {**w, "prefix_racket_mask": np.zeros_like(w["prefix_racket_mask"])}, norm
                )
            with torch.inference_mode():
                pred = anchor + model(t["x"], t["mask"]).double().numpy() * scale
            delta = pred[selected, 0] - w["future_true"][selected, h]
            mse = float(((delta / scale) ** 2).mean())
            scores[split][condition] = {
                "normalized_mse": mse,
                "mean_miss_pixels": float(np.linalg.norm(delta, axis=-1).mean()),
            }
            recorded = None
            if tuned and split == "val":
                if not np.isclose(
                    scores[split][condition]["mean_miss_pixels"],
                    verified["val_px"],
                    rtol=0,
                    atol=0.01,
                ):
                    raise ValueError(
                        "Export disagrees with the frozen pixel-error validation result."
                    )
            elif ball_only and split == "val":
                recorded = verified["val_mse"]
            elif condition == "available_racket":
                recorded = verified[split]["normalized_mse"]
            if recorded is not None and not np.isclose(mse, recorded, atol=1e-6):
                raise ValueError(f"{split} score disagrees with the frozen checkpoint evaluation.")
        if split == "test":
            rows = np.linspace(0, len(selected) - 1, min(100, len(selected)), dtype=int)
            observations = np.concatenate(
                (
                    np.nan_to_num(w["prefix_obs"][rows]) / size,
                    w["prefix_mask"][rows, :, None],
                    w["prefix_t"][rows, :, None],
                ),
                axis=-1,
            ).astype(np.float32)
            expected = pred[rows]

    wrapped = NativeForecast(MissingRacketSpecialist(model, norm), norm, size.tolist()).eval()
    write_native_model(
        wrapped,
        observations,
        expected,
        size,
        output,
        "HalfSecondForecast",
        "RacketVision human marks",
        "half_second_transformer",
        run_dir,
        horizons=(0.5,),
    )
    report = {
        "checkpoint_sha256": digest,
        "horizon_s": 0.5,
        "training_inputs": "ball only" if ball_only else "ball and observed racket",
        "scores": scores,
    }
    (output / "half_second_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, default=project_root() / "runs/half_ablation/features/no_racket"
    )
    parser.add_argument("--output", type=Path, default=outputs_root() / "native-model")
    args = parser.parse_args()
    torch.set_num_threads(2)
    export(args.run, args.output)
