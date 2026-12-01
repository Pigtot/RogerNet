# ------------------------------------------------------------
# train.py — teach a forecaster from examples, and keep honest logs.
#
# Words:
#   loss       = a "mistake score": average squared distance between the
#                predicted and the observed future (normalised units).
#                Only DETECTED future frames count (masked loss).
#   gradient   = for every weight, the direction and rate in which the loss
#                would increase; the optimiser (AdamW) steps the other way.
#                Gradients describe the MODEL's sensitivity, not ball motion.
#   epoch      = one pass over all training windows.
#   checkpoint = saved weights; we keep the epoch with the lowest VALIDATION
#                loss. The test split is never used for this choice.
#
# Logs written to <run>/logs/: <name>_steps.csv (loss + total gradient norm
# per step), <name>_layer_grads.csv (gradient norm per module per step),
# <name>_epochs.csv (train/val loss per epoch).
# ------------------------------------------------------------

from __future__ import annotations

import csv
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rogernet.models.features import Normalizer, denormalize_positions

EpochCallback = Callable[[int, float, float], None]  # epoch number (1-based), training loss, validation loss


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 8          # stop if validation loss hasn't improved for this many epochs
    grad_clip: float = 1.0     # cap on the total gradient norm (logged BEFORE clipping)
    device: str = "auto"
    log_every: int = 50        # copy logs from the GPU every N steps (one transfer instead of N syncs)
    backend: str = "torch"     # "torch" (reference, CPU/MPS) or "mlx" (Apple GPU via MLX; see train_mlx.py)
    mlx_tf32: bool = False     # MLX only: allow reduced-precision float32 matmuls (faster, ~1e-3 rel. error)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def masked_mse(pred: torch.Tensor, y: torch.Tensor, y_mask: torch.Tensor) -> torch.Tensor:
    m = y_mask.unsqueeze(-1).to(pred.dtype)
    return ((pred - y) ** 2 * m).sum() / (m.sum() * pred.shape[-1]).clamp_min(1.0)


def _module_of(param_name: str) -> str:
    return param_name.rsplit(".", 1)[0] if "." in param_name else param_name


@torch.no_grad()
def evaluate_loss(model: nn.Module, t: dict, device: torch.device, batch: int = 2048) -> float:
    model.eval()
    tot, n = 0.0, 0.0
    for s in range(0, len(t["x"]), batch):
        sl = slice(s, s + batch)
        pred = model(t["x"][sl].to(device), t["mask"][sl].to(device))
        m = t["y_mask"][sl].to(device)
        loss = masked_mse(pred, t["y"][sl].to(device), m)
        w = float(m.sum())
        tot += float(loss) * w
        n += w
    return tot / max(n, 1.0)


@torch.no_grad()
def predict_positions(model: nn.Module, t: dict, norm: Normalizer, device: torch.device,
                      batch: int = 2048) -> np.ndarray:
    model.eval()
    outs = [model(t["x"][s:s + batch].to(device), t["mask"][s:s + batch].to(device)).cpu()
            for s in range(0, len(t["x"]), batch)]
    return denormalize_positions(torch.cat(outs), t["anchor"], norm)


predict_metres = predict_positions


def train_model(model: nn.Module, train_t: dict, val_t: dict, cfg: TrainConfig, run_dir: Path,
                name: str, seed: int, *, on_epoch: EpochCallback | None = None) -> dict:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    device = pick_device(cfg.device)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    logs = run_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    modules = sorted({_module_of(n) for n, p in model.named_parameters() if p.requires_grad})
    files = ExitStack()  # closes all three log files even if training crashes
    f_steps = files.enter_context(open(logs / f"{name}_steps.csv", "w", newline=""))  # noqa: SIM115 (ExitStack closes it)
    f_layers = files.enter_context(open(logs / f"{name}_layer_grads.csv", "w", newline=""))  # noqa: SIM115 (ExitStack closes it)
    f_epochs = files.enter_context(open(logs / f"{name}_epochs.csv", "w", newline=""))  # noqa: SIM115 (ExitStack closes it)
    w_steps, w_layers, w_epochs = csv.writer(f_steps), csv.writer(f_layers), csv.writer(f_epochs)
    w_steps.writerow(["step", "epoch", "train_loss", "grad_norm"])
    w_layers.writerow(["step"] + modules)
    w_epochs.writerow(["epoch", "train_loss_mean", "val_loss", "seconds"])

    best, best_epoch, bad, step = float("inf"), -1, 0, 0
    n = len(train_t["x"])
    # whole training set lives on the device once (it is small) — no per-batch host→device copies
    D = {k: train_t[k].to(device) for k in ("x", "mask", "y", "y_mask")}
    params = [(pn, p) for pn, p in model.named_parameters() if p.requires_grad]
    group = torch.tensor([modules.index(_module_of(pn)) for pn, _ in params], device=device)
    buf: list[torch.Tensor] = []        # per-step [loss, Σgrad² per module], kept ON the device
    buf_meta: list[tuple[int, int]] = []  # (step, epoch) for each buffered row

    def flush(losses: list[float]) -> None:
        """Copy buffered log rows to the CPU in ONE transfer (avoids a GPU sync every step)."""
        if not buf:
            return
        arr = torch.stack(buf).cpu().numpy()
        for (st, ep), row in zip(buf_meta, arr, strict=True):
            total = float(np.sqrt(row[1:].sum()))
            if not np.isfinite(total) or not np.isfinite(row[0]):
                raise FloatingPointError(f"non-finite loss/gradient at step {st}")
            losses.append(float(row[0]))
            w_steps.writerow([st, ep, f"{row[0]:.6g}", f"{total:.6g}"])
            w_layers.writerow([st] + [f"{np.sqrt(v):.6g}" for v in row[1:]])
        buf.clear()
        buf_meta.clear()

    t_start = time.perf_counter()
    try:
        for epoch in range(cfg.epochs):
            model.train()
            perm = torch.randperm(n, generator=gen).to(device)
            losses: list[float] = []
            for s in range(0, n, cfg.batch_size):
                idx = perm[s:s + cfg.batch_size]
                loss = masked_mse(model(D["x"][idx], D["mask"][idx]), D["y"][idx], D["y_mask"][idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grads = [p.grad.detach() if p.grad is not None else torch.zeros_like(p) for _, p in params]
                sq = torch.stack(torch._foreach_norm(grads)) ** 2   # one fused kernel for all tensors
                per_mod = torch.zeros(len(modules), device=device).index_add_(0, group, sq)
                buf.append(torch.cat([loss.detach().reshape(1), per_mod]))
                buf_meta.append((step, epoch))
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)  # logged norm is BEFORE clipping
                opt.step()
                step += 1
                if len(buf) >= cfg.log_every:
                    flush(losses)
            flush(losses)
            val = evaluate_loss(model, val_t, device)
            mean_loss = float(np.mean(losses))
            w_epochs.writerow([epoch, f"{mean_loss:.6g}", f"{val:.6g}",
                               f"{time.perf_counter() - t_start:.2f}"])
            if val < best - 1e-6:
                best, best_epoch, bad = val, epoch, 0
                torch.save(model.state_dict(), run_dir / "checkpoints" / f"{name}.pt")
            else:
                bad += 1
            if on_epoch is not None:
                f_epochs.flush()
                on_epoch(epoch + 1, mean_loss, val)
            if bad and bad >= cfg.patience:
                break
    finally:
        files.close()
    model.load_state_dict(torch.load(run_dir / "checkpoints" / f"{name}.pt", map_location=device))
    return {"name": name, "seed": seed, "device": str(device), "best_val_loss": best,
            "best_epoch": best_epoch, "epochs_run": epoch + 1, "steps": step,
            "seconds": time.perf_counter() - t_start,
            "params": sum(p.numel() for p in model.parameters()), "config": asdict(cfg)}
