# ------------------------------------------------------------
# nets.py — the player transformer and a GRU, in PyTorch (MPS or CPU).
#
# Player transformer [Choice: sizes]:
#   each past frame (all 17 joints + their velocities + time, 103 numbers) → one token
#   + learned position embedding, prepend [CLS], L pre-norm self-attention blocks
#   (the SAME Block as the rally transformer: rogernet.rally.nets_torch.Block)
#   → [CLS] → Linear → every joint's displacement for all 50 future frames at once (direct).
# All past frames are ≤ t0, so attention may look at the whole prefix (no causal mask needed).
# Identical maths + parameter names to nets_mlx.py, so MLX-trained weights load here.
# Joint-token transformer (variant): one token per JOINT (its whole past second: 50 positions +
#   50 velocities) + a learned joint embedding; attention runs ACROSS BODY PARTS (wrist ↔ shoulder
#   ↔ hips), and each token predicts its own joint's next second. Same input tensor, same output.
# GRU baseline: reads the same tokens in order and predicts through the same output layer.
# ------------------------------------------------------------

from __future__ import annotations

import torch
from torch import nn

from rogernet.motion.windows import N_IN, N_OUT
from rogernet.rally.nets_torch import Block


class PlayerTransformer(nn.Module):
    def __init__(
        self, P: int, H: int, d: int = 128, heads: int = 4, layers: int = 3, ff: int = 384
    ):
        super().__init__()
        self.P, self.H = P, H
        self.embed = nn.Linear(N_IN, d)
        self.pos = nn.Parameter(torch.randn(P, d) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, d) * 0.02)
        self.layers = nn.ModuleList([Block(d, heads, ff) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, H * N_OUT)

    def forward(self, x, return_attn: bool = False):
        B = x.shape[0]
        h = self.embed(x) + self.pos
        h = torch.cat([self.cls[None].expand(B, 1, -1), h], dim=1)
        attn = []
        for blk in self.layers:
            if return_attn:
                h, w = blk(h, return_attn=True)
                attn.append(w)
            else:
                h = blk(h)
        out = self.head(self.ln_f(h[:, 0])).reshape(B, self.H, N_OUT)
        return (out, attn) if return_attn else out


def joint_tokens(x, P: int):
    """(B, P, 103) frame tokens → (B, 17, P·6) joint tokens: positions then velocities per frame."""
    B = x.shape[0]
    pos = x[..., :51].reshape(B, P, 17, 3)
    vel = x[..., 51:102].reshape(B, P, 17, 3)
    return torch.cat([pos, vel], dim=-1).permute(0, 2, 1, 3).reshape(B, 17, P * 6)


class PlayerJointTransformer(nn.Module):
    def __init__(
        self, P: int, H: int, d: int = 128, heads: int = 4, layers: int = 3, ff: int = 384
    ):
        super().__init__()
        self.P, self.H = P, H
        self.embed = nn.Linear(P * 6, d)
        self.joint = nn.Parameter(torch.randn(17, d) * 0.02)
        self.layers = nn.ModuleList([Block(d, heads, ff) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, H * 3)

    def forward(self, x):
        B = x.shape[0]
        h = self.embed(joint_tokens(x, self.P)) + self.joint  # (B, 17, d)
        for blk in self.layers:
            h = blk(h)
        out = self.head(self.ln_f(h)).reshape(B, 17, self.H, 3)  # each joint's own future
        return out.permute(0, 2, 1, 3).reshape(B, self.H, N_OUT)


class PlayerGRU(nn.Module):
    def __init__(self, P: int, H: int, hidden: int = 256, layers: int = 2):
        super().__init__()
        self.H = H
        self.gru = nn.GRU(N_IN, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, H * N_OUT)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1]).reshape(x.shape[0], self.H, N_OUT)
