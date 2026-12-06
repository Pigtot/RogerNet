# ------------------------------------------------------------
# accel.py — which part of the Apple chip should run which job?
#
#   python -m rogernet accel
#
# The M5 Max has three places that can do neural-network maths:
#   CPU            general-purpose cores
#   GPU            Metal; PyTorch "mps" and MLX run here. On M5 each GPU core also has a
#                  "Neural Accelerator" for matrix maths, which MLX uses (macOS 26.2+) [Published]
#   Neural Engine  (ANE) a separate low-power unit, reachable through Core ML for INFERENCE
#                  only (fp16). Training on it needs private APIs → not used here. [Published]
#
# This module MEASURES, on this Mac, with the same transformer design:
#   training throughput: PyTorch CPU vs PyTorch MPS (GPU) vs MLX (GPU)
#   inference latency (one forecast at a time, like real-time video):
#       PyTorch CPU / MPS vs Core ML with compute units CPU_ONLY / CPU_AND_GPU / CPU_AND_NE / ALL,
#   plus Core ML's own compute plan: which unit each operation is assigned to.
# Results -> outputs/bench/accel.json (+ figure). No training-time promises are derived.
# ------------------------------------------------------------

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rogernet.acquisition.inventory import now_iso
from rogernet.config import outputs_root, project_root
from rogernet.models.features import N_FEATURES
from rogernet.models.transformer import TransformerForecaster

P, H = 20, 25
SIZES = {  # name: (d_model, layers, heads, ff)
    "phase1 (d=64, 2 layers, ~72k params)": (64, 2, 4, 128),
    "brief cap (d=256, 4 layers, ~3.2M params)": (256, 4, 8, 1024),
}


def _data(batch: int, seed: int = 0):
    g = np.random.default_rng(seed)
    x = g.standard_normal((batch, P, N_FEATURES)).astype(np.float32)
    y = g.standard_normal((batch, H, 3)).astype(np.float32)
    return x, y


# ---------------------------------------------------------------- PyTorch training


def torch_train_rate(size, batch: int, device: str, steps: int = 100, warmup: int = 10) -> float:
    d, L, nh, ff = size
    torch.manual_seed(0)
    model = TransformerForecaster(H, d, nh, L, ff).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = (torch.tensor(a, device=device) for a in _data(batch))
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)

    def step():
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()

    for _ in range(warmup):
        step()
    sync()
    t0 = time.perf_counter()
    for _ in range(steps):
        step()
    sync()
    return steps * batch / (time.perf_counter() - t0)


# ---------------------------------------------------------------- MLX training


def mlx_train_rate(size, batch: int, steps: int = 100, warmup: int = 10) -> float:
    import mlx.core as mx
    import mlx.nn as mnn
    import mlx.optimizers as optim

    d, L, nh, ff = size

    class MLXForecaster(mnn.Module):
        """Same design as TransformerForecaster: frame embedding + [CLS] + pre-norm encoder + head."""

        def __init__(self):
            super().__init__()
            self.embed = mnn.Linear(N_FEATURES, d)
            self.cls = mx.zeros((1, 1, d))
            self.encoder = mnn.TransformerEncoder(L, d, nh, ff, norm_first=True)  # ends with a LayerNorm
            self.head = mnn.Linear(d, H * 3)

        def __call__(self, x):
            h = self.embed(x)
            h = mx.concatenate([mx.broadcast_to(self.cls, (h.shape[0], 1, d)), h], axis=1)
            h = self.encoder(h, None)
            return self.head(h[:, 0]).reshape(-1, H, 3)

    mx.random.seed(0)
    model = MLXForecaster()
    opt = optim.AdamW(learning_rate=1e-3)
    xn, yn = _data(batch)
    x, y = mx.array(xn), mx.array(yn)

    def loss_fn(m, xb, yb):
        return mx.mean((m(xb) - yb) ** 2)

    grad_fn = mnn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    @mx.compile  # fuse the whole training step into one GPU program
    def step(xb, yb):
        loss, grads = grad_fn(model, xb, yb)
        opt.update(model, grads)
        return loss

    step = mx.compile(step, inputs=state, outputs=state)
    for _ in range(warmup):
        mx.eval(step(x, y), state)
    t0 = time.perf_counter()
    for _ in range(steps):
        mx.eval(step(x, y), state)   # eval = wait until the GPU has really finished
    return steps * batch / (time.perf_counter() - t0)


# ---------------------------------------------------------------- inference (batch 1)


def _trained_phase1_model() -> tuple[TransformerForecaster, str]:
    ck = project_root() / "runs" / "m1_synthetic" / "latest" / "checkpoints" / "transformer_seed0.pt"
    model = TransformerForecaster(H)
    src = "untrained (no Phase 1 checkpoint found)"
    if ck.exists():
        model.load_state_dict(torch.load(ck, map_location="cpu"))
        src = str(ck.relative_to(project_root()))
    return model.eval(), src


def torch_latency_ms(model: nn.Module, device: str, n: int = 300) -> float:
    m = model.to(device).eval()
    x = torch.tensor(_data(1)[0], device=device)
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)
    with torch.no_grad():
        for _ in range(20):
            m(x)
        sync()
        t0 = time.perf_counter()
        for _ in range(n):
            m(x)
            sync()
    return 1000 * (time.perf_counter() - t0) / n


class ExplicitForward(nn.Module):
    """The SAME trained transformer, written as plain matrix ops (no nn.MultiheadAttention).

    coremltools cannot trace torch 2.15's fused attention layer, so we re-express the forward pass
    with the identical weights (pre-norm encoder, ReLU feed-forward) and VERIFY it matches.
    The benchmark uses all-visible inputs. The video model also passes a visibility mask.
    """

    def __init__(self, m: TransformerForecaster, batch: int = 1, prefix_length: int = P):
        super().__init__()
        self.m = m
        self.B, self.T = batch, prefix_length + 1     # fixed shapes for Core ML tracing
        self.d = m.embed.out_features
        self.nh = m.encoder.layers[0].self_attn.num_heads
        self.dh = self.d // self.nh

    def forward(self, x, visible=None):
        m = self.m
        B, T, d, nh, dh = self.B, self.T, self.d, self.nh, self.dh
        h = m._tokens(x, visible)
        for layer in m.encoder.layers:
            z = layer.norm1(h)
            att = layer.self_attn
            qkv = nn.functional.linear(z, att.in_proj_weight, att.in_proj_bias)
            q, k, v = qkv.split(d, dim=-1)
            q, k, v = (t.reshape(B, T, nh, dh).transpose(1, 2) for t in (q, k, v))
            scores = q @ k.transpose(-1, -2) / dh**0.5
            if visible is not None:
                # The summary token is always present, including for heavily padded prefixes.
                keep = torch.cat([torch.ones_like(visible[:, :1]), visible], dim=1)
                scores = scores + (keep[:, None, None, :].to(scores.dtype) - 1.0) * 1e4
            w = torch.softmax(scores, dim=-1)
            a = (w @ v).transpose(1, 2).reshape(B, T, d)
            h = h + att.out_proj(a)
            z = layer.norm2(h)
            h = h + layer.linear2(torch.relu(layer.linear1(z)))
        return m.head(m.readout_summary(h, visible)).reshape(B, m.H, m.position_dims)


def coreml_results(model: TransformerForecaster, out_dir: Path, n: int = 300) -> dict:
    import coremltools as ct

    model = model.cpu().eval()
    xs = torch.tensor(_data(64, seed=1)[0])
    with torch.no_grad():
        ref = model(xs, None).numpy()
        explicit_err = float(np.abs(ExplicitForward(model, batch=64)(xs).numpy() - ref).max())
    wrapped = ExplicitForward(model, batch=1).eval()
    with torch.no_grad():
        if explicit_err > 1e-4:
            raise RuntimeError(f"explicit re-implementation differs from PyTorch by {explicit_err}")
        traced = torch.jit.trace(wrapped, xs[:1])
    mlmodel = ct.convert(traced, inputs=[ct.TensorType(name="x", shape=(1, P, N_FEATURES))],
                         convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                         minimum_deployment_target=ct.target.macOS15)
    path = out_dir / "phase1_transformer_fp16.mlpackage"
    mlmodel.save(str(path))
    out_name = mlmodel.get_spec().description.output[0].name
    res = {"explicit_vs_pytorch_max_abs_diff_fp32": explicit_err}
    for unit in ("CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL"):
        m = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, unit))
        preds = np.stack([m.predict({"x": xs[i:i + 1].numpy()})[out_name][0] for i in range(len(xs))])
        for _ in range(20):
            m.predict({"x": xs[:1].numpy()})
        t0 = time.perf_counter()
        for _ in range(n):
            m.predict({"x": xs[:1].numpy()})
        res[unit] = {"latency_ms": 1000 * (time.perf_counter() - t0) / n,
                     "max_abs_diff_vs_pytorch_fp32": float(np.abs(preds - ref).max())}
    # which unit does Core ML ASSIGN each op to? (compute plan; needs a compiled model)
    try:
        from coremltools.models.compute_plan import MLComputePlan

        compiled = mlmodel.get_compiled_model_path()
        for unit in ("CPU_AND_NE", "ALL"):
            plan = MLComputePlan.load_from_path(path=compiled, compute_units=getattr(ct.ComputeUnit, unit))
            counts: dict[str, int] = {}
            fn = plan.model_structure.program.functions["main"]
            for op in fn.block.operations:
                usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                if usage is None:
                    continue
                dev = type(usage.preferred_compute_device).__name__
                counts[dev] = counts.get(dev, 0) + 1
            res[unit]["ops_by_preferred_device"] = counts
    except Exception as exc:  # noqa: BLE001 (API differs by version: report, do not fail)
        res["compute_plan_error"] = repr(exc)[:300]
    return res


# ---------------------------------------------------------------- run all + figure


def run() -> dict:
    out = outputs_root() / "bench"
    out.mkdir(parents=True, exist_ok=True)
    import os
    result = {"recorded_at": now_iso(), "train_examples_per_s": {}, "notes": [],
              "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32")}  # "0" = full float32 (project default)
    for name, size in SIZES.items():
        for batch in (64, 1024):
            key = f"{name} | batch {batch}"
            r = {"PyTorch CPU": torch_train_rate(size, batch, "cpu", steps=30 if batch > 64 else 100)}
            if torch.backends.mps.is_available():
                r["PyTorch MPS (GPU)"] = torch_train_rate(size, batch, "mps")
            try:
                r["MLX (GPU)"] = mlx_train_rate(size, batch)
            except Exception as exc:  # noqa: BLE001 (benchmark reports failures instead of stopping)
                result["notes"].append(f"MLX failed for {key}: {exc!r}"[:300])
            result["train_examples_per_s"][key] = r
            print(key, {k: round(v) for k, v in r.items()}, flush=True)
    model, src = _trained_phase1_model()
    result["inference_model"] = src
    lat = {"PyTorch CPU": torch_latency_ms(model, "cpu")}
    if torch.backends.mps.is_available():
        lat["PyTorch MPS (GPU)"] = torch_latency_ms(model, "mps")
    result["inference_latency_ms_batch1"] = lat
    try:
        result["coreml_fp16_batch1"] = coreml_results(_trained_phase1_model()[0], out)
        torch.manual_seed(0)  # timing-only: untrained model at the brief's size cap
        d, L, nh, ff = SIZES["brief cap (d=256, 4 layers, ~3.2M params)"]
        big = TransformerForecaster(H, d, nh, L, ff).eval()
        (out / "big").mkdir(exist_ok=True)
        result["coreml_fp16_batch1_brief_cap_untrained"] = coreml_results(big, out / "big")
        result["inference_latency_ms_batch1_brief_cap"] = {
            "PyTorch CPU": torch_latency_ms(big, "cpu"),
            **({"PyTorch MPS (GPU)": torch_latency_ms(big, "mps")} if torch.backends.mps.is_available() else {})}
    except Exception as exc:  # noqa: BLE001 (benchmark reports failures instead of stopping)
        result["notes"].append(f"Core ML failed: {exc!r}"[:400])
    (out / "accel.json").write_text(json.dumps(result, indent=1))
    _figure(result, out)
    print(json.dumps({k: v for k, v in result.items() if k != "train_examples_per_s"}, indent=1))
    return result


def _figure(res: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    from rogernet.plotting import style

    style.apply()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.78, bottom=0.25, wspace=0.62)
    ax = axes[0]
    keys = list(res["train_examples_per_s"])
    backends = ["PyTorch CPU", "PyTorch MPS (GPU)", "MLX (GPU)"]
    prec = "full fp32" if res.get("mlx_enable_tf32", "0") == "0" else "TF32"
    colors = {"PyTorch CPU": "#8c8c8c", "PyTorch MPS (GPU)": "#E69F00", "MLX (GPU)": "#0B3C8C"}
    hatches = {"PyTorch CPU": "", "PyTorch MPS (GPU)": "//", "MLX (GPU)": "xx"}
    w = 0.26
    for i, b in enumerate(backends):
        vals = [res["train_examples_per_s"][k].get(b, np.nan) for k in keys]
        ax.bar(np.arange(len(keys)) + (i - 1) * w, vals, w, color=colors[b], hatch=hatches[b],
               label=f"{b}, {prec}" if b.startswith("MLX") else b)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(keys)))
    ax.set_xticklabels([("Phase 1 size" if k.startswith("phase1") else "brief cap size") + "\n"
                        + k.split(" | ")[1] for k in keys], fontsize=8.5)
    ax.set_xlabel("Phase 1 size = d 64, 2 layers, ~72k params · brief cap = d 256, 4 layers, ~3.2M params",
                  fontsize=8.5)
    ax.set_ylabel("training examples per second (log scale)")
    ax.set_title("TRAINING throughput (higher = faster)", fontsize=10.5)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25, axis="y", which="both")
    ax2 = axes[1]
    lat = {}
    for tag, pt, cm in (("phase1", "inference_latency_ms_batch1", "coreml_fp16_batch1"),
                        ("cap", "inference_latency_ms_batch1_brief_cap", "coreml_fp16_batch1_brief_cap_untrained")):
        for k, v in res.get(pt, {}).items():
            lat[f"[{tag}] {k}"] = v
        for u, v in res.get(cm, {}).items():
            if isinstance(v, dict) and "latency_ms" in v:
                ne = v.get("ops_by_preferred_device", {})
                where = "" if not ne else (" → Neural Engine" if "MLNeuralEngineComputeDevice" in ne else " → CPU")
                lat[f"[{tag}] Core ML fp16 {u}{where}"] = v["latency_ms"]
    names = list(lat)
    ax2.barh(names, [lat[n] for n in names], color=["#0B3C8C" if "Neural Engine" in n else "#8c8c8c" for n in names],
             hatch=["xx" if "Neural Engine" in n else "" for n in names])
    for i, n in enumerate(names):
        ax2.text(lat[n], i, f" {lat[n]:.2f} ms", va="center", fontsize=8.5)
    ax2.set_xlabel("milliseconds per forecast, batch of 1 (lower = faster)\n[phase1] = trained Phase 1 model, "
                   "[cap] = untrained 3.2M-param model (timing only)", fontsize=9)
    ax2.set_title("INFERENCE: time for one forecast", fontsize=10.5)
    ax2.tick_params(axis="y", labelsize=7.5)
    ax2.invert_yaxis()
    ax2.grid(alpha=0.25, axis="x")
    style.frame(fig, "Which part of the M5 Max should train, and which should run the model?",
                "Same transformer design everywhere. Left: training speed by framework/device. Right: time for one "
                "forecast; '→ Neural Engine' = Core ML's compute plan assigned the ops there.", "MEASURED ON THIS MAC",
                "Random inputs for timing; Core ML runs fp16. The Neural Engine is inference-only via Core ML.")
    style.save(fig, out / "accel", "Speed benchmark of CPU, GPU (PyTorch MPS, MLX) and Neural Engine (Core ML). "
               "Data: outputs/bench/accel.json.")
