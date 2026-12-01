# Train the RacketVision Transformer and publish its measured loss surface every epoch.

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from rogernet.config import load_yaml, project_root
from rogernet.data.racketvision import RacketVisionSpec, load_racketvision
from rogernet.evaluation import landscape
from rogernet.experiments import half_second
from rogernet.experiments.racketvision_protocol import windows_with_targets
from rogernet.models.features import Normalizer, to_tensors
from rogernet.models.transformer import TransformerForecaster
from rogernet.plotting import style
from rogernet.training.diagnostics import flat_params
from rogernet.training.train import TrainConfig, evaluate_loss, train_model

VALIDATION_TARGET = 0.15

CAPTION = (
    "Height is mean squared forecast error in normalized coordinates on the same training examples. "
    "The surface passes through the starting and current weights. The perpendicular direction is "
    "seeded and scaled to the same length. Each epoch gets its own slice. The dotted line samples "
    "the straight line between the two weights. The optimizer can travel outside this plane."
)


def render(directory, epoch, alpha, beta, loss, history, label):
    plt = style.plt
    fig = plt.figure(figsize=(11, 5.8))
    style.frame(fig, f"How far downhill has the Transformer moved?     Epoch {epoch:02d}",
                f"RacketVision ball forecasts  /  {label}  /  Lower ground means smaller errors.", "real",
                "Surface measured on a fixed training sample. The plane changes each epoch.")
    ax = fig.add_axes([0.01, 0.12, 0.53, 0.74], projection="3d", computed_zorder=False)
    a, b = np.meshgrid(alpha, beta)
    ax.plot_surface(a, b, loss, cmap="viridis", alpha=0.88, linewidth=0.2, edgecolor="#43676a")
    mid = len(beta) // 2
    ax.plot(alpha, 0 * alpha, loss[mid], "k:", zorder=3)
    for x, marker, color, name in [(0, "s", "#262733", "Start"), (1, "o", "#f97316", "Now")]:
        i = np.argmin(abs(alpha - x))
        ax.scatter(x, 0, loss[mid, i], s=75, marker=marker, color=color, edgecolor="white",
                   zorder=4, label=name)
    ax.view_init(26, -54)
    ax.set(xlabel="Start → current weights", ylabel="Sideways offset", zlabel="Training sample loss")
    ax.legend(loc="upper left", frameon=False)
    trace = fig.add_axes([0.62, 0.25, 0.35, 0.49])
    values = np.array(history)
    for col, color, series in [(0, "#24558b", "Train"), (1, "#c85a14", "Validation")]:
        trace.plot(np.arange(1, epoch + 1), values[:, col], ".-", color=color, label=series)
    trace.set(xlabel="Epoch", ylabel="Mean squared error", title="Loss after each pass")
    trace.axhline(VALIDATION_TARGET, color="#445544", linestyle="--", label="Target 0.15")
    trace.grid(alpha=0.2)
    trace.legend(frameon=False)
    frame = directory / f"epoch_{epoch:02d}"
    style.save(fig, frame, CAPTION)
    # The native viewer always reads a complete PNG.
    pending = directory / "pending.png"
    pending.write_bytes(frame.with_suffix(".png").read_bytes())
    pending.replace(directory / "live.png")


def prepare_full_horizons(cfg):
    spec = RacketVisionSpec(**cfg["window"])
    dataset = load_racketvision(spec)
    windows = dataset.windows
    train_windows = windows_with_targets(windows["train"])
    norm = Normalizer.fit(train_windows, spec.prefix_s)
    norm.image_size_px = list(reversed(dataset.image_shape))
    train = to_tensors(train_windows, norm)
    val = to_tensors(windows_with_targets(windows["val"]), norm)
    model_kwargs = {**cfg["models"]["transformer"], "dropout": 0.05, "position_dims": 2,
                    "input_features": train["x"].shape[-1]}
    settings = TrainConfig(**{**cfg["train"], "device": "cpu", "epochs": 180, "patience": 20,
                              "lr": 0.0004})
    # Mirror the training examples across the court. Both x displacements and the
    # horizontal screen position (scaled to [-1, 1]) reverse sign together.
    keys = ("x", "mask", "y", "y_mask")
    mirrored = {key: train[key].clone() for key in keys}
    mirrored["x"][:, :, [0, 2]] *= -1
    mirrored["y"][..., 0] *= -1
    train = {key: torch.cat((train[key], mirrored[key])) for key in keys}
    return train, val, norm, model_kwargs, settings


def main(directory, full_horizons=False, training_stride_s=0.065):
    cfg = load_yaml(project_root() / "configs/m2_racketvision_long.yaml")
    seed = cfg["seed"] if full_horizons else half_second.SEED
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    style.apply()
    directory.mkdir(exist_ok=True, parents=True)
    if full_horizons:
        train, val, norm, model_kwargs, settings = prepare_full_horizons(cfg)
        horizons = cfg["window"]["horizons_s"]
        label = "Seven forecast horizons"
    else:
        train, val, norm, model_kwargs, settings = half_second.prepare(cfg["window"], training_stride_s)
        horizons = [half_second.HORIZON_S]
        label = "0.5-second forecast"
    (directory / "normalizer.json").write_text(json.dumps(norm.as_dict(), indent=2))
    model = TransformerForecaster(len(horizons), **model_kwargs)
    # All grid evaluations use a separate model and a fixed, randomly sampled training subset.
    probe = deepcopy(model).eval()
    initial = flat_params(model).numpy()
    indices = np.random.default_rng(seed).choice(len(train["x"]), min(128, len(train["x"])), replace=False)
    sample = {key: train[key][indices] for key in ("x", "mask", "y", "y_mask")}
    alpha = np.linspace(-0.25, 1.25, 19)
    beta = np.linspace(-0.75, 0.75, 13)
    history = []
    start = time.monotonic()
    print(f"{label}  |  Goal: validation loss < {VALIDATION_TARGET:.2f}  |  "
          f"{int(val['y_mask'].sum())} scored validation labels", flush=True)
    print(" EPOCH      TRAIN        VAL     WALL TIME", flush=True)

    def on_epoch(epoch, training, validation):
        print(f" {epoch:2}/{settings.epochs}   {training:8.5f}   {validation:8.5f}   "
              f"{time.monotonic() - start:7.1f}s", flush=True)
        current = flat_params(model).numpy()
        d1, d2, _ = landscape.directions(probe, initial, current, seed)
        loss = landscape.grid(probe, lambda: {"loss": evaluate_loss(probe, sample, torch.device("cpu"))},
                              initial, d1, d2, alpha, beta)["loss"]
        history.append((training, validation))
        np.savez_compressed(directory / f"epoch_{epoch:02d}.npz", alpha=alpha, beta=beta,
                            loss=loss, history=history, initial=initial, d1=d1, d2=d2, indices=indices)
        render(directory, epoch, alpha, beta, loss, history, label)
        # Give the one-second native viewer poll time to display every completed frame.
        time.sleep(1.25)

    result = train_model(model, train, val, settings, directory, "transformer", seed, on_epoch=on_epoch)
    # train_model restores the checkpoint selected on validation before returning.
    verified = evaluate_loss(model, val, torch.device("cpu"))
    result["training_stride_s"] = cfg["window"]["stride_s"] if full_horizons else training_stride_s
    result.update(model_kwargs=model_kwargs, horizons_s=horizons, validation_labels=int(val["y_mask"].sum()),
                  mirrored_training=True, validation_target=VALIDATION_TARGET,
                  verified_validation_loss=verified, target_met=verified < VALIDATION_TARGET)
    (directory / "training_summary.json").write_text(json.dumps(result, indent=2))
    status = "TARGET MET" if result["target_met"] else "TARGET MISSED"
    print(f"{status}  |  Best checkpoint at epoch {result['best_epoch'] + 1}  |  "
          f"Verified validation loss {verified:.6f}  |  Goal < {VALIDATION_TARGET:.2f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--full-horizons", action="store_true", help="Run the original seven-horizon experiment")
    parser.add_argument("--training-stride", type=float, choices=(0.065, 0.12), default=None,
                        help="Seconds between training cutoffs for the half-second specialist")
    args = parser.parse_args()
    if args.full_horizons and args.training_stride is not None:
        parser.error("--training-stride applies only to the half-second specialist")
    artifacts = ("logs", "checkpoints", "training_summary.json", "normalizer.json")
    if any((args.directory / name).exists() for name in artifacts):
        parser.error("This directory already contains training artifacts. Choose a new run directory.")
    main(args.directory, args.full_horizons, args.training_stride or 0.065)
