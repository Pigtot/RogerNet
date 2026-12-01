# ------------------------------------------------------------
# train.py — train the joint models with honest logs (MLX or PyTorch backend).
#
#   mistake score (loss) = joint mixture negative log-likelihood + ½ × winner-takes-all error
#   (see nets_mlx.mixture_loss). Only DETECTED future agent-steps count (masked).
#   checkpoint = epoch with the lowest VALIDATION loss; the test split is never used here.
#
# Logs in <run>/logs/: <name>_steps.csv (loss, nll, wta, gradient norm BEFORE clipping, per
# step) and <name>_epochs.csv (train mean, val loss/nll/wta, seconds). Weights: <name>.npz in
# PyTorch-compatible names (both backends), so evaluation always runs the same PyTorch code.
#
# Backends:
#   mlx    Apple GPU via MLX, whole training step compiled into one GPU program (fastest here)
#   torch  PyTorch on "mps" (Apple GPU) or "cpu" (GRU: CPU is faster — recurrent steps are serial)
# ------------------------------------------------------------

from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class JointTrainConfig:
    epochs: int = 30
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 6
    grad_clip: float = 1.0
    wta_weight: float = 0.5
    backend: str = "mlx"         # mlx | torch
    device: str = "mps"          # torch backend only: mps | cpu
    max_steps_per_epoch: int | None = None   # for quick smoke runs / backend timing


def _writers(logs: Path, name: str):
    logs.mkdir(parents=True, exist_ok=True)
    fs = open(logs / f"{name}_steps.csv", "w", newline="")  # noqa: SIM115 (closed in finally)
    fe = open(logs / f"{name}_epochs.csv", "w", newline="")  # noqa: SIM115
    ws, we = csv.writer(fs), csv.writer(fe)
    ws.writerow(["step", "epoch", "loss", "nll", "wta", "grad_norm"])
    we.writerow(["epoch", "train_loss", "val_loss", "val_nll", "val_wta", "seconds"])
    return fs, fe, ws, we


# ---------------------------------------------------------------- MLX backend


def train_mlx(model, data: dict, cfg: JointTrainConfig, out: Path, name: str, seed: int) -> dict:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    from rogernet.rally.nets_mlx import mixture_loss

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    X, Y, M = (mx.array(data["train"][k]) for k in ("x", "y", "ym"))
    Xv, Yv, Mv = (mx.array(data["val"][k]) for k in ("x", "y", "ym"))
    opt = optim.AdamW(learning_rate=cfg.lr, weight_decay=cfg.weight_decay)

    def loss_fn(m, x, y, ym):
        return mixture_loss(*m(x), y, ym, cfg.wta_weight)[0]

    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    def _step(x, y, ym):
        loss, grads = vg(model, x, y, ym)
        grads, gnorm = optim.clip_grad_norm(grads, cfg.grad_clip)   # gnorm = norm BEFORE clipping
        opt.update(model, grads)
        return loss, gnorm

    step_fn = mx.compile(_step, inputs=state, outputs=state)

    def eval_fn(x, y, ym):
        return mixture_loss(*model(x), y, ym, cfg.wta_weight)

    def evaluate(x, y, ym, bs=4096):
        tot = np.zeros(3)
        n = 0
        for s in range(0, x.shape[0], bs):
            r = eval_fn(x[s:s + bs], y[s:s + bs], ym[s:s + bs])
            mx.eval(r)
            k = min(bs, x.shape[0] - s)
            tot += np.array([float(v) for v in r]) * k
            n += k
        return tot / n

    fs, fe, ws, we = _writers(out / "logs", name)
    best, best_ep, bad, step = np.inf, -1, 0, 0
    t0 = time.perf_counter()
    n = X.shape[0]
    try:
        for ep in range(cfg.epochs):
            perm = rng.permutation(n)
            losses = []
            buf = []
            nb = int(np.ceil(n / cfg.batch_size))
            if cfg.max_steps_per_epoch:
                nb = min(nb, cfg.max_steps_per_epoch)
            for b in range(nb):
                idx = mx.array(perm[b * cfg.batch_size:(b + 1) * cfg.batch_size])
                loss, gn = step_fn(X[idx], Y[idx], M[idx])
                buf.append((step, ep, loss, gn))
                step += 1
                if len(buf) >= 50:                     # one GPU→CPU copy per 50 steps
                    mx.eval([b_[2] for b_ in buf] + [b_[3] for b_ in buf], state)
                    for st, e_, l_, g_ in buf:
                        lv, gv = float(l_), float(g_)
                        if not (np.isfinite(lv) and np.isfinite(gv)):
                            raise FloatingPointError(f"non-finite loss/gradient at step {st}")
                        ws.writerow([st, e_, f"{lv:.6g}", "", "", f"{gv:.6g}"])
                        losses.append(lv)
                    buf.clear()
            mx.eval([b_[2] for b_ in buf] + [b_[3] for b_ in buf], state)
            for st, e_, l_, g_ in buf:
                ws.writerow([st, e_, f"{float(l_):.6g}", "", "", f"{float(g_):.6g}"])
                losses.append(float(l_))
            vl, vn, vw = evaluate(Xv, Yv, Mv)
            we.writerow([ep, f"{np.mean(losses):.6g}", f"{vl:.6g}", f"{vn:.6g}", f"{vw:.6g}",
                         f"{time.perf_counter() - t0:.2f}"])
            fe.flush()
            print(f"    {name} epoch {ep}: train {np.mean(losses):.4f}  val {vl:.4f} (nll {vn:.3f}, wta {vw:.4f})"
                  f"  {time.perf_counter() - t0:.0f}s", flush=True)
            if vl < best - 1e-5:
                best, best_ep, bad = vl, ep, 0
                np.savez(out / "checkpoints" / f"{name}.npz",
                         **{k: np.array(v) for k, v in tree_flatten(model.parameters())})
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
    finally:
        fs.close()
        fe.close()
    return {"name": name, "backend": "mlx (GPU)", "seed": seed, "best_val_loss": float(best), "best_epoch": best_ep,
            "epochs_run": ep + 1, "steps": step, "seconds": time.perf_counter() - t0,
            "examples_per_s": step * cfg.batch_size / (time.perf_counter() - t0),
            "params": int(sum(v.size for _, v in tree_flatten(model.parameters()))), "config": asdict(cfg)}


# ---------------------------------------------------------------- PyTorch backend


def train_torch(model, data: dict, cfg: JointTrainConfig, out: Path, name: str, seed: int) -> dict:
    import torch

    from rogernet.rally.nets_torch import mixture_loss, save_npz

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(cfg.device if (cfg.device != "mps" or torch.backends.mps.is_available()) else "cpu")
    model.to(dev)
    D = {s: {k: torch.tensor(data[s][k], device=dev) for k in ("x", "y", "ym")} for s in ("train", "val")}
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sync = torch.mps.synchronize if dev.type == "mps" else (lambda: None)

    @torch.no_grad()
    def evaluate(d, bs=4096):
        model.eval()
        tot, n = np.zeros(3), 0
        for s in range(0, len(d["x"]), bs):
            r = mixture_loss(*model(d["x"][s:s + bs]), d["y"][s:s + bs], d["ym"][s:s + bs], cfg.wta_weight)
            k = min(bs, len(d["x"]) - s)
            tot += np.array([float(v) for v in r]) * k
            n += k
        model.train()
        return tot / n

    fs, fe, ws, we = _writers(out / "logs", name)
    best, best_ep, bad, step = np.inf, -1, 0, 0
    t0 = time.perf_counter()
    n = len(D["train"]["x"])
    try:
        for ep in range(cfg.epochs):
            model.train()
            perm = torch.tensor(rng.permutation(n), device=dev)
            losses, buf = [], []
            nb = int(np.ceil(n / cfg.batch_size))
            if cfg.max_steps_per_epoch:
                nb = min(nb, cfg.max_steps_per_epoch)
            for b in range(nb):
                idx = perm[b * cfg.batch_size:(b + 1) * cfg.batch_size]
                loss, nll, wta = mixture_loss(*model(D["train"]["x"][idx]), D["train"]["y"][idx],
                                              D["train"]["ym"][idx], cfg.wta_weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)  # returns pre-clip norm
                opt.step()
                buf.append(torch.stack([loss.detach(), nll.detach(), wta.detach(), gn.detach()]))
                step += 1
                if len(buf) >= 50 or b == nb - 1:
                    arr = torch.stack(buf).cpu().numpy()
                    for j, row in enumerate(arr):
                        if not np.isfinite(row).all():
                            raise FloatingPointError(f"non-finite loss/gradient at step {step - len(arr) + j}")
                        ws.writerow([step - len(arr) + j, ep, *(f"{v:.6g}" for v in row)])
                        losses.append(float(row[0]))
                    buf.clear()
            sync()
            vl, vn, vw = evaluate(D["val"])
            we.writerow([ep, f"{np.mean(losses):.6g}", f"{vl:.6g}", f"{vn:.6g}", f"{vw:.6g}",
                         f"{time.perf_counter() - t0:.2f}"])
            fe.flush()
            print(f"    {name} epoch {ep}: train {np.mean(losses):.4f}  val {vl:.4f} (nll {vn:.3f}, wta {vw:.4f})"
                  f"  {time.perf_counter() - t0:.0f}s", flush=True)
            if vl < best - 1e-5:
                best, best_ep, bad = vl, ep, 0
                save_npz(model, out / "checkpoints" / f"{name}.npz")
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
    finally:
        fs.close()
        fe.close()
    return {"name": name, "backend": f"torch ({dev.type})", "seed": seed, "best_val_loss": float(best),
            "best_epoch": best_ep, "epochs_run": ep + 1, "steps": step, "seconds": time.perf_counter() - t0,
            "examples_per_s": step * cfg.batch_size / (time.perf_counter() - t0),
            "params": int(sum(p.numel() for p in model.parameters())), "config": asdict(cfg)}
