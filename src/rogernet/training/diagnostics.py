# ------------------------------------------------------------
# diagnostics.py — training loop that records what happens INSIDE the model.
#
# Same job as train.py (AdamW, gradient clipping, checkpoint = lowest VALIDATION data loss,
# test data never touched), plus measurements at EVERY optimiser step:
#
#   loss terms        each named loss term, unweighted (e.g. data / prefix / physics)
#   gradient norms    total ‖g‖ BEFORE clipping and ‖g‖ actually AFTER clipping (measured,
#                     not assumed), and per module ("layer") before clipping
#   gradient split    for models with several loss terms: a separate gradient for each term,
#                     its size per module, and the dot products between terms (→ cosine =
#                     do the terms push the weights the same way?)
#   weight updates    ‖θ_after − θ_before‖ per module = the step AdamW REALLY took (includes
#                     Adam's rescaling, clipping and weight decay), and ‖θ‖ per module
#   snapshots         full weight vectors at ~60 moments (incl. exactly 0/25/50/75/100% of the
#                     planned steps) for trajectory-over-training figures and optimisation paths
#
# Words: a GRADIENT says, for every weight, which direction (and how steeply) the loss would
# go UP if that weight changed; the optimiser moves the opposite way. It describes the model's
# sensitivity, not ball motion and not attention. A small gradient does NOT mean good
# predictions (a stuck or saturated model also has small gradients).
#
# Logs (in <run>/logs/):
#   <name>_steps.csv     one row per step (scalars)
#   <name>_epochs.csv    one row per epoch (training means + validation terms + validation ADE/FDE in m)
#   <name>_modules.npz   per-module matrices (steps × modules) — only when record_modules=True.
#                        gpre/upd/par/g_<term> hold SUMS OF SQUARES per module (√ → L2 norm);
#                        dot_<a>_<b> hold per-module dot products between term gradients.
#   <name>_modules.json  module names, parameter counts and kinds
# Snapshots: <run>/checkpoints/<name>_snapshots.npz (git-ignored, like all checkpoints).
#
# GPU rule (AGENTS.md): no .cpu()/float() per step. Rows are buffered on the device and copied
# to the CPU every `log_every` steps in one transfer per quantity.
# ------------------------------------------------------------

from __future__ import annotations

import csv
import json
import math
import re
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rogernet.training.train import TrainConfig, pick_device

# loss_fn(model, batch, train) -> {"term": scalar tensor (unweighted)}
LossFn = Callable[[nn.Module, dict[str, torch.Tensor], bool], dict[str, torch.Tensor]]


@dataclass
class DiagConfig(TrainConfig):
    n_snapshots: int = 60          # weight snapshots spread evenly over the planned steps
    record_modules: bool = True    # per-module matrices (big); off for extra seeds


_RNN = re.compile(r"(weight|bias)_(ih|hh)_l(\d+)$")


def module_of(param_name: str) -> str:
    """Group parameters into "layers". GRU tensors are split per layer and input/recurrent part."""
    head, _, last = param_name.rpartition(".")
    m = _RNN.match(last)
    if m:
        return f"{head}.l{m.group(3)}.{'input' if m.group(2) == 'ih' else 'recurrent'}"
    return head or last


def module_table(model: nn.Module) -> tuple[list[str], torch.Tensor, list[dict]]:
    """Module names (in parameter order of first appearance), element→module index, info rows."""
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    mods: list[str] = []
    for n, _ in params:
        if module_of(n) not in mods:
            mods.append(module_of(n))
    seg = torch.cat([torch.full((p.numel(),), mods.index(module_of(n)), dtype=torch.long) for n, p in params])
    info = []
    for m in mods:
        tensors = [(n, p) for n, p in params if module_of(n) == m]
        info.append({"module": m, "n_params": int(sum(p.numel() for _, p in tensors)),
                     "tensors": {n: list(p.shape) for n, p in tensors}})
    return mods, seg, info


def flat_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters() if p.requires_grad])


def load_flat(model: nn.Module, vec: torch.Tensor) -> None:
    torch.nn.utils.vector_to_parameters(vec.to(next(model.parameters()).device),
                                        [p for p in model.parameters() if p.requires_grad])


def snapshot_steps(total: int, n: int) -> list[int]:
    """Evenly spread steps including exactly 0, 25, 50, 75 and 100% of `total`."""
    s = {round(total * f) for f in (0, 0.25, 0.5, 0.75, 1.0)} | {round(total * i / n) for i in range(n + 1)}
    return sorted(s)


@torch.no_grad()
def evaluate(model: nn.Module, loss_fn: LossFn, t: dict, device: torch.device, target_scale: torch.Tensor,
             batch: int = 1024) -> dict[str, float]:
    """Validation: each loss term (fixed collocation grid) + ADE/FDE in metres vs the exact truth."""
    model.eval()
    sums: dict[str, float] = {}
    n_tot, ade, fde = 0, 0.0, 0.0
    s = target_scale.to(device)
    for a in range(0, len(t["x"]), batch):
        b = {k: v[a:a + batch].to(device) for k, v in t.items() if k != "anchor"}
        n = len(b["x"])
        for k, v in loss_fn(model, b, False).items():
            sums[k] = sums.get(k, 0.0) + float(v) * n
        err = ((model(b["x"], b["mask"]) - b["y_true"]) * s).norm(dim=-1)   # (n, H) metres
        ade += float(err.mean(1).sum())
        fde += float(err[:, -1].sum())
        n_tot += n
    out = {f"val_{k}": v / n_tot for k, v in sums.items()}
    out.update(val_ade_m=ade / n_tot, val_fde_m=fde / n_tot)
    return out


def train_diagnosed(model: nn.Module, loss_fn: LossFn, weights: dict[str, float], train_t: dict, val_t: dict,
                    cfg: DiagConfig, run_dir: Path, name: str, seed: int, target_scale: list[float]) -> dict:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    device = pick_device(cfg.device)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    logs, ckpt = run_dir / "logs", run_dir / "checkpoints"
    logs.mkdir(parents=True, exist_ok=True)
    ckpt.mkdir(exist_ok=True)
    ts = torch.tensor(target_scale, dtype=torch.float32)

    params = [p for p in model.parameters() if p.requires_grad]
    mods, seg_cpu, minfo = module_table(model)
    seg = seg_cpu.to(device)
    M = len(mods)
    (logs / f"{name}_modules.json").write_text(json.dumps(minfo, indent=1))
    terms = list(weights)
    multi = len(terms) > 1
    pairs = list(combinations(terms, 2)) if multi else []

    n = len(train_t["x"])
    per_epoch = math.ceil(n / cfg.batch_size)
    total_planned = cfg.epochs * per_epoch
    snap_at = set(snapshot_steps(total_planned, cfg.n_snapshots))
    snaps: dict[int, np.ndarray] = {}

    def per_mod(v: torch.Tensor) -> torch.Tensor:          # Σ over each module's elements
        return torch.zeros(M, device=device, dtype=v.dtype).index_add_(0, seg, v)

    # --- log files
    files = ExitStack()
    f_steps = files.enter_context(open(logs / f"{name}_steps.csv", "w", newline=""))  # noqa: SIM115 (ExitStack closes it)
    f_epochs = files.enter_context(open(logs / f"{name}_epochs.csv", "w", newline=""))  # noqa: SIM115 (ExitStack closes it)
    w_steps, w_epochs = csv.writer(f_steps), csv.writer(f_epochs)
    scal_cols = (["loss_total"] + [f"loss_{k}" for k in terms]
                 + ["grad_norm_pre_clip", "grad_norm_post_clip", "update_norm", "param_norm"]
                 + ([f"grad_norm_{k}" for k in terms] + [f"cos_{a}_{b}" for a, b in pairs] if multi else []))
    w_steps.writerow(["step", "epoch", "clipped"] + scal_cols)
    epoch_header_written = False

    D = {k: train_t[k].to(device) for k in ("x", "mask", "y", "y_mask", "y_true")}
    buf: list[dict[str, torch.Tensor]] = []
    meta: list[tuple[int, int]] = []
    mod_store: dict[str, list[np.ndarray]] = {}
    step_store: list[int] = []

    def flush(train_losses: list[float]) -> None:
        if not buf:
            return
        host = {k: torch.stack([b[k] for b in buf]).cpu().numpy() for k in buf[0]}  # one copy per quantity
        for i, (st, ep) in enumerate(meta):
            g_pre = math.sqrt(host["gpre"][i].sum())
            g_post = float(host["gpost"][i])
            vals = [float(host["loss_total"][i])] + [float(host[f"loss_{k}"][i]) for k in terms]
            vals += [g_pre, g_post, math.sqrt(host["upd"][i].sum()), math.sqrt(host["par"][i].sum())]
            if multi:
                nk = {k: math.sqrt(host[f"g_{k}"][i].sum()) for k in terms}
                vals += [nk[k] for k in terms]
                vals += [float(host[f"dot_{a}_{b}"][i].sum()) / max(nk[a] * nk[b], 1e-30) for a, b in pairs]
            if not all(np.isfinite(vals)):
                raise FloatingPointError(f"{name}: non-finite loss/gradient at step {st}")
            train_losses.append(vals[0])
            w_steps.writerow([st, ep, int(g_pre > cfg.grad_clip)] + [f"{v:.6g}" for v in vals])
        if cfg.record_modules:
            step_store.extend(st for st, _ in meta)
            for k in ["gpre", "upd", "par"] + [f"g_{t}" for t in terms if multi] + \
                     [f"dot_{a}_{b}" for a, b in pairs]:
                mod_store.setdefault(k, []).append(host[k].astype(np.float32))
        buf.clear()
        meta.clear()

    best, best_epoch, bad, step = float("inf"), -1, 0, 0
    history: list[dict] = []
    t_start = time.perf_counter()
    epoch = -1
    try:
        for epoch in range(cfg.epochs):
            model.train()
            perm = torch.randperm(n, generator=gen).to(device)
            train_losses: list[float] = []
            for s in range(0, n, cfg.batch_size):
                if step in snap_at:
                    snaps[step] = flat_params(model).cpu().numpy()
                idx = perm[s:s + cfg.batch_size]
                batch = {k: v[idx] for k, v in D.items()}
                L = loss_fn(model, batch, True)
                total = sum(weights[k] * L[k] for k in terms)
                # one gradient per loss term (unweighted), then the weighted sum is what AdamW uses
                gk = {}
                for j, k in enumerate(terms):
                    gs = torch.autograd.grad(L[k], params, retain_graph=j < len(terms) - 1, allow_unused=True)
                    gk[k] = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                                       for g, p in zip(gs, params, strict=True)])
                g = sum(weights[k] * gk[k] for k in terms)
                o = 0
                for p in params:                                  # .grad are views into g
                    p.grad = g[o:o + p.numel()].view_as(p)
                    o += p.numel()
                row = {"loss_total": total.detach(), "gpre": per_mod(g * g)}
                for k in terms:
                    row[f"loss_{k}"] = L[k].detach()
                if multi:
                    for k in terms:
                        row[f"g_{k}"] = per_mod(gk[k] * gk[k])
                    for a, b in pairs:
                        row[f"dot_{a}_{b}"] = per_mod(gk[a] * gk[b])
                nn.utils.clip_grad_norm_(params, cfg.grad_clip)   # scales the views → scales g in place
                row["gpost"] = g.norm()                           # measured after clipping
                before = flat_params(model).clone()
                opt.step()
                after = flat_params(model)
                d = after - before
                row["upd"] = per_mod(d * d)
                row["par"] = per_mod(after * after)
                buf.append(row)
                meta.append((step, epoch))
                step += 1
                if len(buf) >= cfg.log_every:
                    flush(train_losses)
            flush(train_losses)
            val = evaluate(model, loss_fn, val_t, device, ts)
            rec = {"epoch": epoch, "step": step, "train_loss_total_mean": float(np.mean(train_losses)), **val,
                   "seconds": time.perf_counter() - t_start}
            history.append(rec)
            if not epoch_header_written:
                w_epochs.writerow(list(rec))
                epoch_header_written = True
            w_epochs.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in rec.values()])
            f_epochs.flush()
            # checkpoint choice: lowest VALIDATION data loss (same criterion for every model)
            if val["val_data"] < best - 1e-7:
                best, best_epoch, bad = val["val_data"], epoch, 0
                torch.save(model.state_dict(), ckpt / f"{name}.pt")
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
        snaps[step] = flat_params(model).cpu().numpy()            # weights after the LAST step
    finally:
        files.close()
        if cfg.record_modules and mod_store:
            np.savez_compressed(logs / f"{name}_modules.npz", steps=np.asarray(step_store), modules=np.asarray(mods),
                                n_params=np.asarray([m["n_params"] for m in minfo]),
                                **{k: np.concatenate(v) for k, v in mod_store.items()})
    np.savez_compressed(ckpt / f"{name}_snapshots.npz", steps=np.asarray(sorted(snaps)),
                        theta=np.stack([snaps[k] for k in sorted(snaps)]))
    final_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    torch.save(final_state, ckpt / f"{name}_final.pt")
    model.load_state_dict(torch.load(ckpt / f"{name}.pt", map_location=device))
    return {"name": name, "seed": seed, "device": str(device), "best_val_data_loss": best, "best_epoch": best_epoch,
            "epochs_run": epoch + 1, "steps": step, "steps_planned": total_planned, "steps_per_epoch": per_epoch,
            "seconds": time.perf_counter() - t_start, "params": int(sum(p.numel() for p in params)),
            "loss_weights": weights, "modules": mods, "config": asdict(cfg)}
