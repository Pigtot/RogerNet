# ------------------------------------------------------------
# train_mlx.py — the MLX version of training/train.py (same rules, same log files).
#
# Same as the PyTorch loop:
#   * masked mean-squared "mistake score" on detected future frames only
#   * AdamW with the SAME settings (bias correction ON, weight decay from config)
#   * gradient norm logged BEFORE clipping, per module, every step
#   * checkpoint = epoch with the lowest VALIDATION loss; early stopping (patience)
#   * logs: <run>/logs/<name>_steps.csv, _layer_grads.csv, _epochs.csv
# Different (MLX-specific):
#   * the whole training step is compiled into one GPU program (mx.compile)
#   * work is queued asynchronously (mx.async_eval); logs are copied to the CPU every
#     `log_every` steps, so the GPU is never stalled waiting for Python
#   * checkpoints are .safetensors files
# Precision: full float32 unless MLX_ENABLE_TF32=1 (see models/mlx_models.py).
# ------------------------------------------------------------

from __future__ import annotations

import csv
import os
import time
from contextlib import ExitStack
from dataclasses import asdict
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten

from rogernet.models import mlx_models  # sets MLX_ENABLE_TF32 default before mlx loads
from rogernet.models.features import Normalizer
from rogernet.training.train import EpochCallback, TrainConfig

BUILDERS = {"transformer": mlx_models.MLXTransformerForecaster, "GRU": mlx_models.MLXGRUForecaster}


def _module_of(name: str) -> str:
    return name.rsplit(".", 1)[0] if "." in name else name


def _np(t) -> np.ndarray:
    """torch tensor or numpy → numpy (features.to_tensors gives torch tensors)."""
    return t.numpy() if hasattr(t, "numpy") else np.asarray(t)


def to_mx(t: dict) -> dict:
    return {"x": mx.array(_np(t["x"])), "mask": mx.array(_np(t["mask"])), "y": mx.array(_np(t["y"])),
            "y_mask": mx.array(_np(t["y_mask"]))}


def masked_mse(pred, y, y_mask):
    m = y_mask[..., None].astype(pred.dtype)
    return ((pred - y) ** 2 * m).sum() / mx.maximum(m.sum() * pred.shape[-1], 1.0)


def evaluate_loss(model, t: dict, batch: int = 2048) -> float:
    tot, n = 0.0, 0.0
    for s in range(0, t["x"].shape[0], batch):
        sl = slice(s, s + batch)
        m = t["y_mask"][sl]
        loss = masked_mse(model(t["x"][sl], t["mask"][sl]), t["y"][sl], m)
        w = float(m.sum())
        tot += float(loss) * w
        n += w
    return tot / max(n, 1.0)


def predict_positions(model, t: dict, norm: Normalizer, batch: int = 2048) -> np.ndarray:
    """Denormalized forecasts (windows, horizons, position dimensions)."""
    x, mask = mx.array(_np(t["x"])), mx.array(_np(t["mask"]))
    outs = [np.array(model(x[s:s + batch], mask[s:s + batch])) for s in range(0, x.shape[0], batch)]
    pred = np.concatenate(outs).astype(np.float64)
    return pred * np.asarray(norm.target_scale) + _np(t["anchor"])[:, None]


predict_metres = predict_positions


def train_model(model: nn.Module, train_t: dict, val_t: dict, cfg: TrainConfig, run_dir: Path, name: str,
                seed: int, *, on_epoch: EpochCallback | None = None) -> dict:
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    D, V = to_mx(train_t), to_mx(val_t)
    mx.eval(model.parameters())
    # AdamW exactly like PyTorch's defaults: bias correction on, same betas/eps, decoupled weight decay
    opt = optim.AdamW(learning_rate=cfg.lr, weight_decay=cfg.weight_decay, betas=[0.9, 0.999], eps=1e-8,
                      bias_correction=True)
    names = [k for k, _ in tree_flatten(model.trainable_parameters())]
    modules = sorted({_module_of(k) for k in names})
    group = np.array([modules.index(_module_of(k)) for k in names])

    def loss_fn(m, x, mask, y, ym):
        return masked_mse(m(x, mask), y, ym)

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, mask, y, ym):
        loss, grads = loss_and_grad(model, x, mask, y, ym)
        sq = mx.stack([(g * g).sum() for _, g in tree_flatten(grads)])   # per-parameter Σgrad² (pre-clip)
        grads, _ = optim.clip_grad_norm(grads, cfg.grad_clip)
        opt.update(model, grads)
        return loss, sq

    logs = run_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    ckpt = run_dir / "checkpoints" / f"{name}.safetensors"
    files = ExitStack()
    w_steps = csv.writer(files.enter_context(open(logs / f"{name}_steps.csv", "w", newline="")))  # noqa: SIM115
    w_layers = csv.writer(files.enter_context(open(logs / f"{name}_layer_grads.csv", "w", newline="")))  # noqa: SIM115
    f_epochs = files.enter_context(open(logs / f"{name}_epochs.csv", "w", newline=""))  # noqa: SIM115
    w_epochs = csv.writer(f_epochs)
    w_steps.writerow(["step", "epoch", "train_loss", "grad_norm"])
    w_layers.writerow(["step"] + modules)
    w_epochs.writerow(["epoch", "train_loss_mean", "val_loss", "seconds"])

    buf: list[tuple[int, int, mx.array, mx.array]] = []

    def flush(losses: list[float]) -> None:
        if not buf:
            return
        L = np.array(mx.stack([b[2] for b in buf]))
        S = np.array(mx.stack([b[3] for b in buf]))           # (steps, params)
        for (st, ep, _, _), lv, sq in zip(buf, L, S, strict=True):
            per_mod = np.bincount(group, weights=sq, minlength=len(modules))
            total = float(np.sqrt(per_mod.sum()))
            if not (np.isfinite(total) and np.isfinite(lv)):
                raise FloatingPointError(f"non-finite loss/gradient at step {st}")
            losses.append(float(lv))
            w_steps.writerow([st, ep, f"{lv:.6g}", f"{total:.6g}"])
            w_layers.writerow([st] + [f"{np.sqrt(v):.6g}" for v in per_mod])
        buf.clear()

    best, best_epoch, bad, stp = float("inf"), -1, 0, 0
    n = D["x"].shape[0]
    t_start = time.perf_counter()
    try:
        for epoch in range(cfg.epochs):
            perm = mx.array(rng.permutation(n))
            losses: list[float] = []
            for s in range(0, n, cfg.batch_size):
                idx = perm[s:s + cfg.batch_size]
                loss, sq = step(D["x"][idx], D["mask"][idx], D["y"][idx], D["y_mask"][idx])
                mx.async_eval(loss, sq, state)      # queue the work; don't wait for it
                buf.append((stp, epoch, loss, sq))
                stp += 1
                if len(buf) >= cfg.log_every:
                    flush(losses)
            flush(losses)
            val = evaluate_loss(model, V)
            mean_loss = float(np.mean(losses))
            w_epochs.writerow([epoch, f"{mean_loss:.6g}", f"{val:.6g}", f"{time.perf_counter() - t_start:.2f}"])
            if val < best - 1e-6:
                best, best_epoch, bad = val, epoch, 0
                model.save_weights(str(ckpt))
            else:
                bad += 1
            if on_epoch is not None:
                f_epochs.flush()
                on_epoch(epoch + 1, mean_loss, val)
            if bad and bad >= cfg.patience:
                break
    finally:
        files.close()
    model.load_weights(str(ckpt))
    return {"name": name, "seed": seed, "device": f"mlx-{mx.default_device()}".replace("Device(", "").rstrip(")"),
            "backend": "mlx", "mlx_tf32": os.environ.get("MLX_ENABLE_TF32"), "best_val_loss": best,
            "best_epoch": best_epoch, "epochs_run": epoch + 1, "steps": stp,
            "seconds": time.perf_counter() - t_start,
            "params": int(sum(v.size for _, v in tree_flatten(model.parameters()))), "config": asdict(cfg)}
