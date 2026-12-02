# ------------------------------------------------------------
# train.py — fit the player networks (mistake score = mean squared joint displacement error,
# in decimetres², over all 17 joints × 50 future frames).
#
# Backends: MLX on the Apple GPU (transformer; whole step compiled) or PyTorch on MPS/CPU (GRU).
# Checkpoint = epoch with the lowest VALIDATION loss (validation players only; test players are
# never touched here). Logs: <name>_epochs.csv (train mean, val, seconds) and <name>_steps.csv
# (loss + gradient norm BEFORE clipping, every step). Weights: <name>.npz in PyTorch names.
# ------------------------------------------------------------

from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class MotionTrainConfig:
    epochs: int = 80
    batch_size: int = 128
    lr: float = 5e-4
    weight_decay: float = 1e-4
    patience: int = 12
    grad_clip: float = 1.0


class _Logs:
    def __init__(self, d: Path, name: str):
        d.mkdir(parents=True, exist_ok=True)
        self.fs = open(d / f"{name}_steps.csv", "w", newline="")  # noqa: SIM115 (closed in close())
        self.fe = open(d / f"{name}_epochs.csv", "w", newline="")  # noqa: SIM115
        self.ws, self.we = csv.writer(self.fs), csv.writer(self.fe)
        self.ws.writerow(["step", "epoch", "loss", "grad_norm"])
        self.we.writerow(["epoch", "train_loss", "val_loss", "seconds"])

    def close(self):
        self.fs.close()
        self.fe.close()


def train_mlx(model, data: dict, cfg: MotionTrainConfig, out: Path, name: str, seed: int) -> dict:
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx import nn
    from mlx.utils import tree_flatten

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    X, Y = mx.array(data["train"]["x"]), mx.array(data["train"]["y"])
    Xv, Yv = mx.array(data["val"]["x"]), mx.array(data["val"]["y"])
    opt = optim.AdamW(learning_rate=cfg.lr, weight_decay=cfg.weight_decay)
    vg = nn.value_and_grad(model, lambda m, x, y: mx.mean((m(x) - y) ** 2))
    state = [model.state, opt.state]

    def _step(x, y):
        loss, g = vg(model, x, y)
        g, gn = optim.clip_grad_norm(g, cfg.grad_clip)
        opt.update(model, g)
        return loss, gn

    step = mx.compile(_step, inputs=state, outputs=state)

    def val_loss():
        tot = 0.0
        for s in range(0, Xv.shape[0], 2048):
            r = mx.mean((model(Xv[s : s + 2048]) - Yv[s : s + 2048]) ** 2)
            tot += float(r) * min(2048, Xv.shape[0] - s)
        return tot / Xv.shape[0]

    logs = _Logs(out / "logs", name)
    best, best_ep, bad, k, t0 = np.inf, -1, 0, 0, time.perf_counter()
    try:
        for ep in range(cfg.epochs):
            perm = rng.permutation(X.shape[0])
            buf = []
            for b in range(0, len(perm), cfg.batch_size):
                idx = mx.array(perm[b : b + cfg.batch_size])
                buf.append((k, *step(X[idx], Y[idx])))
                k += 1
            mx.eval([b_[1] for b_ in buf] + [b_[2] for b_ in buf], state)
            losses = []
            for st, l_, g_ in buf:
                lv, gv = float(l_), float(g_)
                if not (np.isfinite(lv) and np.isfinite(gv)):
                    raise FloatingPointError(f"non-finite loss/gradient at step {st}")
                logs.ws.writerow([st, ep, f"{lv:.6g}", f"{gv:.6g}"])
                losses.append(lv)
            vl = val_loss()
            logs.we.writerow(
                [ep, f"{np.mean(losses):.6g}", f"{vl:.6g}", f"{time.perf_counter() - t0:.2f}"]
            )
            if vl < best - 1e-6:
                best, best_ep, bad = vl, ep, 0
                np.savez(
                    out / "checkpoints" / f"{name}.npz",
                    **{n: np.array(v) for n, v in tree_flatten(model.parameters())},
                )
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
    finally:
        logs.close()
    return {
        "name": name,
        "backend": "mlx (GPU)",
        "best_val_loss_dm2": best,
        "best_epoch": best_ep,
        "epochs_run": ep + 1,
        "steps": k,
        "seconds": time.perf_counter() - t0,
        "params": int(sum(v.size for _, v in tree_flatten(model.parameters()))),
        "config": asdict(cfg),
    }


def train_torch(
    model, data: dict, cfg: MotionTrainConfig, out: Path, name: str, seed: int, device: str = "mps"
) -> dict:
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device if device == "cpu" or torch.backends.mps.is_available() else "cpu")
    model.to(dev)
    X, Y = (torch.tensor(data["train"][k], device=dev) for k in ("x", "y"))
    Xv, Yv = (torch.tensor(data["val"][k], device=dev) for k in ("x", "y"))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    logs = _Logs(out / "logs", name)
    best, best_ep, bad, k, t0 = np.inf, -1, 0, 0, time.perf_counter()
    try:
        for ep in range(cfg.epochs):
            model.train()
            perm = torch.tensor(rng.permutation(len(X)), device=dev)
            buf = []
            for b in range(0, len(perm), cfg.batch_size):
                idx = perm[b : b + cfg.batch_size]
                loss = torch.mean((model(X[idx]) - Y[idx]) ** 2)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()
                buf.append(torch.stack([loss.detach(), gn.detach()]))
            arr = torch.stack(buf).cpu().numpy()
            for row in arr:
                if not np.isfinite(row).all():
                    raise FloatingPointError(f"non-finite loss/gradient at step {k}")
                logs.ws.writerow([k, ep, f"{row[0]:.6g}", f"{row[1]:.6g}"])
                k += 1
            model.eval()
            with torch.no_grad():
                vl = float(
                    sum(
                        float(torch.mean((model(Xv[s : s + 2048]) - Yv[s : s + 2048]) ** 2))
                        * len(Xv[s : s + 2048])
                        for s in range(0, len(Xv), 2048)
                    )
                    / len(Xv)
                )
            logs.we.writerow(
                [ep, f"{arr[:, 0].mean():.6g}", f"{vl:.6g}", f"{time.perf_counter() - t0:.2f}"]
            )
            if vl < best - 1e-6:
                best, best_ep, bad = vl, ep, 0
                np.savez(
                    out / "checkpoints" / f"{name}.npz",
                    **{n: v.detach().cpu().numpy() for n, v in model.state_dict().items()},
                )
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
    finally:
        logs.close()
    return {
        "name": name,
        "backend": f"torch ({dev.type})",
        "best_val_loss_dm2": best,
        "best_epoch": best_ep,
        "epochs_run": ep + 1,
        "steps": k,
        "seconds": time.perf_counter() - t0,
        "params": int(sum(p.numel() for p in model.parameters())),
        "config": asdict(cfg),
    }
