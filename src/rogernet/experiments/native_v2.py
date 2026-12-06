# Validate RogerNet v2 on matched long windows, then export the selected Swift model.
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from rogernet.data.racketvision import RacketVisionSpec, load_racketvision
from rogernet.evaluation.metrics import cluster_bootstrap_mean
from rogernet.experiments.native_export import HORIZONS, NativeForecast, write_native_model
from rogernet.models.features import Normalizer, prefix_tensors
from rogernet.models.transformer import TransformerForecaster
from rogernet.training.train import predict_positions


class ShortAndLong(nn.Module):
    """Take +0.2 s from the short network and keep each later lead from the long network."""

    def __init__(self, short, long):
        super().__init__()
        self.short = short
        self.long = long

    def forward(self, observations):
        return torch.cat((self.short(observations)[:, :1], self.long(observations)[:, 1:]), dim=1)


def checkpoint_sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def restore(run, short=False):
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    norm = Normalizer(**json.loads((run / "normalizer.json").read_text()))
    leads = tuple(cfg["window"]["horizons_s"])
    expected = HORIZONS[:2] if short else HORIZONS
    if leads != expected or cfg["window"]["max_prefix_labels"] != 8 or norm.prefix_s != 1:
        raise ValueError(f"Unexpected model interface in {run}")
    options = cfg["models"]["RogerNet" if short else "transformer"]
    model = TransformerForecaster(
        len(leads),
        position_dims=2,
        input_features=norm.ball_features,
        ball_features=norm.ball_features,
        **options,
    )
    if short:
        import mlx.core as mx

        if options.get("readout") != "ordered" or not options.get("local_motion"):
            raise ValueError("Supply the v2 benchmark run with its trained ordered-motion model.")
        # This is the fixed example seed from the v2 author's usage guide.
        path = run / "seed1/checkpoints/RogerNet.safetensors"
        weights = mx.load(str(path))
        state = {}
        for name in model.state_dict():
            key = name.replace("encoder.layers.", "blocks.").replace("self_attn.", "attention.")
            key = key.replace(".norm1.", ".ln1.").replace(".norm2.", ".ln2.")
            if ".in_proj_" in key:
                prefix, suffix = key.split(".in_proj_")
                pieces = [
                    np.array(weights[f"{prefix}.{piece}_proj.{suffix}"])
                    for piece in ("query", "key", "value")
                ]
                state[name] = torch.from_numpy(np.concatenate(pieces, axis=0))
            else:
                state[name] = torch.from_numpy(np.array(weights[key]))
        model.load_state_dict(state)
    else:
        path = run / "checkpoints/transformer.pt"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval(), norm, checkpoint_sha(path)


def positions(state, windows):
    model, norm, _ = state
    return predict_positions(model, prefix_tensors(windows, norm), norm, torch.device("cpu"))


def means(windows, pred):
    n = pred.shape[1]
    distances = np.linalg.norm(pred - windows["future_true"][:, :n], axis=-1)
    return np.nanmean(np.where(windows["future_mask"][:, :n], distances, np.nan), axis=0)


def run(shipped_run, seven_run, short_run, output):
    cfg = yaml.safe_load((shipped_run / "config.yaml").read_text())
    data = load_racketvision(RacketVisionSpec(**cfg["window"]))
    for source in (shipped_run, seven_run, short_run):
        if json.loads((source / "splits.json").read_text()) != data.splits:
            raise ValueError(f"Split mismatch in {source}")
    configs = {
        "shipped": restore(shipped_run),
        "v2_seven": restore(seven_run),
        "v2_short": restore(short_run, short=True),
    }
    validation = data.windows["val"]
    errors = {
        name: means(validation, positions(state, validation)) for name, state in configs.items()
    }
    # Criteria recorded before training. The three long leads contribute equally.
    long_improved = (
        errors["v2_seven"][-3:].mean() < errors["shipped"][-3:].mean()
        and errors["v2_seven"][-3] <= errors["shipped"][-3]
    )
    long_name = "v2_seven" if long_improved else "shipped"
    short_name = min(configs, key=lambda name: errors[name][0])
    model_sources = [short_name] + [long_name] * 6
    size = np.array(data.image_shape[::-1], dtype=np.float32)

    def native(name):
        model, norm, _ = configs[name]
        return NativeForecast(model, norm, size)

    module = native(long_name)
    if short_name != long_name:
        module = ShortAndLong(native(short_name), module)

    # The upstream benchmark saved predictions from the actual MLX checkpoint. Check
    # our conversion after freezing routing, including padded and partly visible rows.
    with np.load(short_run / "predictions.npz", allow_pickle=False) as saved:
        selected = np.linspace(0, len(saved["prefix_obs"]) - 1, 100, dtype=int)
        windows = {k: saved[k][selected] for k in ("prefix_obs", "prefix_t", "prefix_mask")}
        transfer_error = float(
            np.abs(positions(configs["v2_short"], windows) - saved["RogerNet_1"][selected]).max()
        )
        if not np.isfinite(transfer_error) or transfer_error > 0.1:
            raise ValueError(f"MLX-to-PyTorch transfer error is {transfer_error} px")

    test = data.windows["test"]
    forecast = positions(configs[long_name], test)
    forecast[:, :1] = positions(configs[short_name], test)[:, :1]
    previous = positions(configs["shipped"], test)
    measured = test["future_mask"][:, 0]
    target = test["future_true"][measured, 0]
    change = np.linalg.norm(forecast[measured, 0] - target, axis=-1) - np.linalg.norm(
        previous[measured, 0] - target, axis=-1
    )
    paired = cluster_bootstrap_mean(change, test["match_id"][measured], n_boot=10000, seed=17)
    selected = np.linspace(0, len(forecast) - 1, 100, dtype=int)
    rows = np.concatenate(
        [
            np.nan_to_num(test["prefix_obs"][selected] / size),
            test["prefix_mask"][selected, :, None],
            test["prefix_t"][selected, :, None],
        ],
        axis=-1,
    )
    hashes = {name: state[2] for name, state in configs.items()}
    summary = {
        "horizons_s": HORIZONS,
        "sources": model_sources,
        "checkpoint_sha256": hashes,
        "short_checkpoint_seed": 1,
        "long_checkpoint_seed": 0,
        "long_gate": "lower equal-weight validation mean at 3/4/5 s and no increase at 3 s",
        "short_gate": "lowest validation mean at 0.2 s on identical five-second-continuing windows",
        "validation_groups": len(data.splits["val"]),
        "test_groups": len(data.splits["test"]),
        "validation_targets": validation["future_mask"].sum(axis=0).tolist(),
        "test_targets": test["future_mask"].sum(axis=0).tolist(),
        "validation_means_px": {key: val.tolist() for key, val in errors.items()},
        "shipped_test_means_px": means(test, previous).tolist(),
        "selected_minus_shipped_at_0.2s_mean_and_95pct_px": paired,
        "selected_test_means_px": means(test, forecast).tolist(),
        "mlx_transfer_max_error_px": transfer_error,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "v2_selection.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_native_model(
        module.eval(),
        rows.astype(np.float32),
        forecast[selected],
        size,
        output,
        "LongForecast",
        "RacketVision human marks",
        "transformer",
        output / "v2_selection.json",
        metadata={
            "per_horizon_sources": json.dumps(model_sources),
            "checkpoint_sha256": json.dumps(hashes),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shipped-run", type=Path, default=Path("runs/m2_racketvision_long/latest")
    )
    parser.add_argument(
        "--seven-run", type=Path, default=Path("runs/m2_racketvision_long_v2/latest")
    )
    parser.add_argument("--short-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/native-v2-selected"))
    args = parser.parse_args()
    run(args.shipped_run, args.seven_run, args.short_run, args.output)
