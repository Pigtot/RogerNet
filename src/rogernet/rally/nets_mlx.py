# ------------------------------------------------------------
# nets_mlx.py — the joint rally transformer in MLX (Apple's array framework; runs on the GPU
# and uses the M5's per-core neural accelerators for matrix maths). Training backend.
#
# Measured on this Mac (`python -m rogernet accel`): MLX trained the same small transformer
# ~3× faster than PyTorch MPS at batch 64, ~1.5–2× at batch 1024 → we TRAIN here.
# nets_torch.py has the identical network with identical parameter names, so the trained
# weights load into PyTorch (MPS/CPU) for evaluation; a test checks both give the same output.
#
# Network (all sizes are [Choice], well under the brief's 10M-parameter cap):
#   frame tokens (B, P, 11) → Linear → + learned position embedding → prepend [CLS]
#   → L pre-norm transformer blocks (self-attention over the whole observed prefix; all of it
#     is ≤ t0, so no causal mask is needed for direct multi-horizon prediction)
#   → final LayerNorm on [CLS] → three heads, ONE SHARED MODE INDEX k for all three agents:
#       mu      (B, K, H, 7)   future displacements: ball xyz | A xy | B xy
#       logsig  (B, K, H, 3)   log spread per agent and horizon (isotropic Gaussian)
#       logits  (B, K)         mode weights (softmax → "model weights", calibration measured)
# A mode is a complete joint future: the ball AND both players come from the same k.
# ------------------------------------------------------------

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from rogernet.rally.features import N_IN, N_OUT

LOG2PI = math.log(2 * math.pi)
AGENT_DIMS = (3, 2, 2)


class Block(nn.Module):
    def __init__(self, d: int, heads: int, ff: int):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(d)
        self.attn_qkv = nn.Linear(d, 3 * d)
        self.attn_out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, ff)
        self.ff2 = nn.Linear(ff, d)

    def __call__(self, h):
        B, T, d = h.shape
        nh, dh = self.heads, d // self.heads
        q, k, v = mx.split(self.attn_qkv(self.ln1(h)), 3, axis=-1)
        q, k, v = (a.reshape(B, T, nh, dh).transpose(0, 2, 1, 3) for a in (q, k, v))
        w = mx.softmax((q @ k.transpose(0, 1, 3, 2)) / math.sqrt(dh), axis=-1)   # (B, nh, T, T)
        a = (w @ v).transpose(0, 2, 1, 3).reshape(B, T, d)
        h = h + self.attn_out(a)
        return h + self.ff2(nn.gelu(self.ff1(self.ln2(h))))


class JointTransformer(nn.Module):
    def __init__(self, P: int, H: int, K: int = 3, d: int = 128, heads: int = 4, layers: int = 3, ff: int = 256):
        super().__init__()
        self.P, self.H, self.K = P, H, K
        self.embed = nn.Linear(N_IN, d)
        self.pos = mx.random.normal((P, d)) * 0.02
        self.cls = mx.random.normal((1, d)) * 0.02
        self.layers = [Block(d, heads, ff) for _ in range(layers)]
        self.ln_f = nn.LayerNorm(d)
        self.head_mu = nn.Linear(d, K * H * N_OUT)
        self.head_sig = nn.Linear(d, K * H * 3)
        self.head_logit = nn.Linear(d, K)

    def __call__(self, x):
        B = x.shape[0]
        h = self.embed(x) + self.pos
        h = mx.concatenate([mx.broadcast_to(self.cls[None], (B, 1, h.shape[-1])), h], axis=1)
        for blk in self.layers:
            h = blk(h)
        z = self.ln_f(h[:, 0])
        mu = self.head_mu(z).reshape(B, self.K, self.H, N_OUT)
        logsig = mx.clip(self.head_sig(z).reshape(B, self.K, self.H, 3), -6.0, 3.0)
        return mu, logsig, self.head_logit(z)


def per_agent_se(mu, y):
    """Squared error per agent: (B, K, H, 3) from mu (B, K, H, 7) and y (B, H, 7)."""
    d = (mu - y[:, None]) ** 2
    return mx.stack([d[..., 0:3].sum(-1), d[..., 3:5].sum(-1), d[..., 5:7].sum(-1)], axis=-1)


def mixture_loss(mu, logsig, logits, y, ym, wta_weight: float = 0.5):
    """Joint mixture negative log-likelihood (+ winner-takes-all regression for stable modes).

    Each mode's likelihood multiplies over ALL agents and horizons, so the mixture weights rank
    complete joint futures. Normalised per detected agent-step. Returns (total, nll, wta).
    """
    se = per_agent_se(mu, y)                                          # (B, K, H, 3)
    dims = mx.array(AGENT_DIMS, dtype=mu.dtype)
    ll = -0.5 * se * mx.exp(-2 * logsig) - dims * logsig - 0.5 * dims * LOG2PI
    ll = (ll * ym[:, None]).sum(axis=(2, 3))                         # (B, K)
    n = mx.maximum(ym.sum(axis=(1, 2)), 1.0)                          # (B,)
    logpi = logits - mx.logsumexp(logits, axis=1, keepdims=True)
    nll = -mx.logsumexp(logpi + ll, axis=1) / n
    joint = (se * ym[:, None]).sum(axis=(2, 3)) / n[:, None]          # (B, K)
    wta = joint.min(axis=1)
    return (nll + wta_weight * wta).mean(), nll.mean(), wta.mean()
