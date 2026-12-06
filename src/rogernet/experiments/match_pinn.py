# Train and verify the PINN match adapter on the same real-video protocol as the GRU and transformer.
from __future__ import annotations

import argparse
import copy
import json
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from rogernet.acquisition.inventory import sha256_file
from rogernet.config import outputs_root, project_root
from rogernet.data.racketvision import RacketVisionSpec, load_racketvision
from rogernet.evaluation.racketvision import score_forecasts
from rogernet.experiments.native_export import HORIZONS
from rogernet.models.match_pinn import MatchPINN
from rogernet.models.pinn import ConditionalPINN


def data_tensors(windows, size):
    rows = np.concatenate(
        (
            np.nan_to_num(windows["prefix_obs"] / size),
            windows["prefix_mask"][..., None],
            windows["prefix_t"][..., None],
        ),
        axis=-1,
    )
    return tuple(
        torch.as_tensor(value, dtype=torch.float32)
        for value in (rows, np.nan_to_num(windows["future_obs"] / size), windows["future_mask"])
    )


def masked_loss(prediction, target, mask):
    # Equal pixel errors carry equal weight on either axis of 1920 x 1080 footage.
    diff = (prediction - target) * prediction.new_tensor([1.0, 1080 / 1920])
    return (diff.square() * mask[:, :, None]).sum() / (2 * mask.sum()).clamp_min(1)


def build_prior(run):
    config = yaml.safe_load((run / "config.yaml").read_text())
    if config["pinn_loss"]["lambda_physics"] <= 0 or config["window"]["horizon_s"] != 0.5:
        raise ValueError(
            "A half-second M3 free-flight checkpoint trained with physics is required."
        )
    prior = ConditionalPINN(round(config["fps"] * 0.5), **config["models"]["pinn"])
    weights = run / "checkpoints/PINN_seed0.pt"
    prior.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return prior, weights


def train(prior_run):
    torch.manual_seed(0)
    torch.set_num_threads(3)
    prior, physics_weights = build_prior(prior_run)
    model = MatchPINN(prior)
    data = load_racketvision(RacketVisionSpec(horizons_s=HORIZONS))
    size = np.array(data.image_shape[::-1], np.float32)
    sets = {k: data_tensors(w, size) for k, w in data.windows.items()}
    train_x, train_y, train_m = sets["train"]
    val_x, val_y, val_m = sets["val"]
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.002)
    best, best_val, best_epoch = None, float("inf"), -1
    log = []
    for epoch in range(65):
        for batch in torch.randperm(len(train_x)).split(192):
            optimizer.zero_grad(set_to_none=True)
            loss = masked_loss(model(train_x[batch]), train_y[batch], train_m[batch])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            val = masked_loss(model(val_x), val_y, val_m).item()
        log.append(val)
        if val < best_val:
            best, best_val, best_epoch = copy.deepcopy(model.state_dict()), val, epoch
        elif epoch - best_epoch >= 9:
            break
    if best is None:
        raise ValueError("No finite validation checkpoint")
    model.load_state_dict(best)
    model.eval()
    with torch.no_grad():
        predicted = model(sets["test"][0]).numpy() * size

    root = project_root() / "runs/match_pinn"
    root.mkdir(parents=True, exist_ok=True)
    run = root / datetime.now().strftime("%Y%m%d-%H%M%S-%f_seed0")
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        torch.save(best, stage / "adapter.pt")
        rows = score_forecasts(
            {"PINN match adapter": predicted},
            data.windows["test"],
            np.array(HORIZONS),
            seed=0,
            n_boot=500,
        )
        meta = {
            "prior_checkpoint": str(physics_weights.resolve()),
            "prior_sha256": sha256_file(physics_weights),
            "seed": 0,
            "best_epoch": best_epoch,
            "validation_losses": log,
            "heldout_metrics": rows,
            "release": data.provenance,
            "splits": data.splits,
        }
        (stage / "metrics.json").write_text(json.dumps(meta, indent=2) + "\n")
        np.savez_compressed(
            stage / "test.npz",
            observations=sets["test"][0].numpy(),
            expected_px=predicted,
            size=size,
        )
        stage.rename(run)
    print(
        "PINN match adapter",
        [(r["horizon_s"], round(r["mean_error_px"])) for r in rows],
        flush=True,
    )
    return run


def export(run, prior_run):
    from rogernet.experiments.native_export import write_native_model

    prior, _ = build_prior(prior_run)
    model = MatchPINN(prior).eval()
    model.load_state_dict(torch.load(run / "adapter.pt", map_location="cpu", weights_only=True))
    with np.load(run / "test.npz") as f:
        selected = np.linspace(0, len(f["observations"]) - 1, 100, dtype=int)
        write_native_model(
            model,
            f["observations"][selected],
            f["expected_px"][selected],
            f["size"],
            outputs_root() / "native-model",
            "PINNForecast",
            "RacketVision human marks + M3 free-flight PINN",
            "pinn",
            run,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, default=project_root() / "runs/m3_diagnostics/latest")
    parser.add_argument(
        "--export", type=Path, metavar="RUN", help="Export an existing training run"
    )
    args = parser.parse_args()
    if args.export:
        export(args.export, args.prior)
    else:
        print(train(args.prior))
