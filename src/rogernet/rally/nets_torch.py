# ------------------------------------------------------------
# nets_torch.py — the SAME joint transformer in PyTorch (MPS or CPU), plus a GRU baseline.
#
# Parameter names and maths match nets_mlx.py exactly (pre-norm blocks, exact GELU, LayerNorm
# eps 1e-5), so weights trained in MLX load here unchanged (load_npz). Used for evaluation on
# MPS and as an alternative training backend (`train.backend: torch`).
#
# GRUJoint: the "small recurrent model" baseline. Reads the same frame tokens one at a time
# and predicts through the same three heads (K = 1 by default), so the loss and every metric
# are identical to the transformer's.
# ------------------------------------------------------------

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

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

    def forward(self, h, return_attn: bool = False):
        B, T, d = h.shape
        nh, dh = self.heads, d // self.heads
        q, k, v = self.attn_qkv(self.ln1(h)).chunk(3, dim=-1)
        q, k, v = (a.reshape(B, T, nh, dh).transpose(1, 2) for a in (q, k, v))
        w = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(dh), dim=-1)   # (B, nh, T, T)
        a = (w @ v).transpose(1, 2).reshape(B, T, d)
        h = h + self.attn_out(a)
        h = h + self.ff2(nn.functional.gelu(self.ff1(self.ln2(h))))
        return (h, w) if return_attn else h


class JointTransformer(nn.Module):
    def __init__(self, P: int, H: int, K: int = 3, d: int = 128, heads: int = 4, layers: int = 3, ff: int = 256):
        super().__init__()
        self.P, self.H, self.K = P, H, K
        self.embed = nn.Linear(N_IN, d)
        self.pos = nn.Parameter(torch.randn(P, d) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, d) * 0.02)
        self.layers = nn.ModuleList([Block(d, heads, ff) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head_mu = nn.Linear(d, K * H * N_OUT)
        self.head_sig = nn.Linear(d, K * H * 3)
        self.head_logit = nn.Linear(d, K)

    def forward(self, x):
        B = x.shape[0]
        h = self.embed(x) + self.pos
        h = torch.cat([self.cls[None].expand(B, 1, -1), h], dim=1)
        for blk in self.layers:
            h = blk(h)
        z = self.ln_f(h[:, 0])
        mu = self.head_mu(z).reshape(B, self.K, self.H, N_OUT)
        logsig = self.head_sig(z).reshape(B, self.K, self.H, 3).clamp(-6.0, 3.0)
        return mu, logsig, self.head_logit(z)


class GRUJoint(nn.Module):
    """Small recurrent baseline with the same inputs and output heads."""

    def __init__(self, P: int, H: int, K: int = 1, hidden: int = 128, layers: int = 2):
        super().__init__()
        self.P, self.H, self.K = P, H, K
        self.gru = nn.GRU(N_IN, hidden, num_layers=layers, batch_first=True)
        self.head_mu = nn.Linear(hidden, K * H * N_OUT)
        self.head_sig = nn.Linear(hidden, K * H * 3)
        self.head_logit = nn.Linear(hidden, K)

    def forward(self, x):
        out, _ = self.gru(x)
        z = out[:, -1]
        B = x.shape[0]
        return (self.head_mu(z).reshape(B, self.K, self.H, N_OUT),
                self.head_sig(z).reshape(B, self.K, self.H, 3).clamp(-6.0, 3.0), self.head_logit(z))


def mixture_loss(mu, logsig, logits, y, ym, wta_weight: float = 0.5):
    """Identical to nets_mlx.mixture_loss (see there for the explanation)."""
    d = (mu - y[:, None]) ** 2
    se = torch.stack([d[..., 0:3].sum(-1), d[..., 3:5].sum(-1), d[..., 5:7].sum(-1)], dim=-1)
    dims = torch.tensor(AGENT_DIMS, dtype=mu.dtype, device=mu.device)
    ll = -0.5 * se * torch.exp(-2 * logsig) - dims * logsig - 0.5 * dims * LOG2PI
    ll = (ll * ym[:, None]).sum(dim=(2, 3))
    n = ym.sum(dim=(1, 2)).clamp_min(1.0)
    logpi = torch.log_softmax(logits, dim=1)
    nll = -torch.logsumexp(logpi + ll, dim=1) / n
    joint = (se * ym[:, None]).sum(dim=(2, 3)) / n[:, None]
    wta = joint.min(dim=1).values
    return (nll + wta_weight * wta).mean(), nll.mean(), wta.mean()


def load_npz(model: nn.Module, path) -> dict:
    """Load weights saved by train.py (either backend). Returns the npz metadata keys."""
    z = np.load(path)
    sd = {k: torch.from_numpy(z[k]) for k in z.files}
    missing, unexpected = model.load_state_dict(sd, strict=True), None
    del missing, unexpected
    return {k: z[k].shape for k in z.files}


def save_npz(model: nn.Module, path) -> None:
    np.savez(path, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})
