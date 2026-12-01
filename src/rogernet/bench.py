# ------------------------------------------------------------
# bench.py — smoke test + honest speed benchmark on THIS Mac.
#
# smoke():     a few training steps of a tiny transformer on CPU and MPS;
#              checks the loss is finite and goes down, gradients are finite.
# benchmark(): brief's recipe — warm up, time ~100 representative steps,
#              call torch.mps.synchronize() so GPU work is really finished
#              before reading the clock, time data loading SEPARATELY, and
#              report examples/second + memory numbers. No promises about
#              full training time are derived from this.
#
# Model = the brief's starting cap: 4 layers, width 256, 8 heads,
# feed-forward 1024, batch 16 (< 10 M parameters). Input = 64 time steps of
# a 16-number frame embedding (ball/racket/mask/time features stand-in).
# ------------------------------------------------------------

from __future__ import annotations

import json
import math
import time

import torch
from torch import nn

from rogernet.acquisition.inventory import now_iso
from rogernet.config import outputs_root
from rogernet.device import get_device

SEQ, FEAT, HORIZONS = 64, 16, 6


class TinyForecaster(nn.Module):
    """Stand-in transformer with the brief's size cap (used only for timing/smoke)."""

    def __init__(self, d: int = 256, layers: int = 4, heads: int = 8, ff: int = 1024):
        super().__init__()
        self.embed = nn.Linear(FEAT, d)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(d, HORIZONS * 2)  # (x, y) at 6 future horizons

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(self.embed(x))
        return self.head(h[:, -1]).view(-1, HORIZONS, 2)


def _batch(n: int, device: torch.device, g: torch.Generator):
    x = torch.randn(n, SEQ, FEAT, generator=g)
    y = x[:, -1, :2].unsqueeze(1).repeat(1, HORIZONS, 1) * 0.5  # learnable toy target
    return x.to(device), y.to(device)


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def smoke() -> dict:
    out = {}
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for dev in devices:
        torch.manual_seed(0)
        device = torch.device(dev)
        model = TinyForecaster().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        g = torch.Generator().manual_seed(0)
        x, y = _batch(16, device, g)
        losses = []
        for _ in range(30):  # overfit one batch: loss must fall
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(x), y)
            loss.backward()
            grads_finite = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            opt.step()
            losses.append(loss.item())
        ok = all(math.isfinite(v) for v in losses) and grads_finite and losses[-1] < 0.5 * losses[0]
        out[dev] = {"first_loss": losses[0], "last_loss": losses[-1], "grads_finite": grads_finite, "ok": ok}
        print(f"smoke {dev}: loss {losses[0]:.4f} -> {losses[-1]:.4f}  grads finite={grads_finite}  "
              f"{'OK' if ok else 'FAIL'}")
    if not all(v["ok"] for v in out.values()):
        raise SystemExit("smoke test failed")
    return out


def benchmark(steps: int = 100, device: str = "auto", batch: int = 16, warmup: int = 15) -> dict:
    dev = get_device() if device == "auto" else torch.device(device)
    torch.manual_seed(0)
    model = TinyForecaster().to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    g = torch.Generator().manual_seed(0)

    # --- data loading timed on its own (CPU tensor creation + host->device copy) ---
    t0 = time.perf_counter()
    batches = [_batch(batch, dev, g) for _ in range(steps + warmup)]
    _sync(dev)
    data_s = time.perf_counter() - t0

    def step(x, y):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()

    for x, y in batches[:warmup]:  # warm-up: kernels compile / caches fill
        step(x, y)
    _sync(dev)
    t0 = time.perf_counter()
    for x, y in batches[warmup:]:
        step(x, y)
    _sync(dev)  # wait for the GPU to really finish
    train_s = time.perf_counter() - t0

    res = {
        "recorded_at": now_iso(), "device": str(dev), "params": n_params, "batch": batch, "seq_len": SEQ,
        "timed_steps": steps, "warmup_steps": warmup,
        "train_seconds": train_s, "steps_per_s": steps / train_s, "examples_per_s": steps * batch / train_s,
        "data_seconds_total": data_s, "data_ms_per_batch": 1000 * data_s / (steps + warmup),
    }
    if dev.type == "mps":
        res |= {"mps_current_allocated_MB": torch.mps.current_allocated_memory() / 1e6,
                "mps_driver_allocated_MB": torch.mps.driver_allocated_memory() / 1e6,
                "mps_recommended_max_GB": torch.mps.recommended_max_memory() / 1e9}
    out = outputs_root() / "bench"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"bench_{dev.type}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res
