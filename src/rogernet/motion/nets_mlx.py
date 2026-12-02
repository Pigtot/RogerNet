# ------------------------------------------------------------
# nets_mlx.py — the player transformer in MLX (training backend on the Apple GPU).
# Same maths and parameter names as nets.PlayerTransformer; reuses the rally transformer Block.
# ------------------------------------------------------------

from __future__ import annotations

import mlx.core as mx
from mlx import nn

from rogernet.motion.windows import N_IN, N_OUT
from rogernet.rally.nets_mlx import Block


class PlayerTransformer(nn.Module):
    def __init__(
        self, P: int, H: int, d: int = 128, heads: int = 4, layers: int = 3, ff: int = 384
    ):
        super().__init__()
        self.P, self.H = P, H
        self.embed = nn.Linear(N_IN, d)
        self.pos = mx.random.normal((P, d)) * 0.02
        self.cls = mx.random.normal((1, d)) * 0.02
        self.layers = [Block(d, heads, ff) for _ in range(layers)]
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, H * N_OUT)

    def __call__(self, x):
        B = x.shape[0]
        h = self.embed(x) + self.pos
        h = mx.concatenate([mx.broadcast_to(self.cls[None], (B, 1, h.shape[-1])), h], axis=1)
        for blk in self.layers:
            h = blk(h)
        return self.head(self.ln_f(h[:, 0])).reshape(B, self.H, N_OUT)


def joint_tokens(x, P: int):
    B = x.shape[0]
    pos = x[..., :51].reshape(B, P, 17, 3)
    vel = x[..., 51:102].reshape(B, P, 17, 3)
    return mx.concatenate([pos, vel], axis=-1).transpose(0, 2, 1, 3).reshape(B, 17, P * 6)


class PlayerJointTransformer(nn.Module):
    """Same as nets.PlayerJointTransformer: one token per joint, attention across body parts."""

    def __init__(
        self, P: int, H: int, d: int = 128, heads: int = 4, layers: int = 3, ff: int = 384
    ):
        super().__init__()
        self.P, self.H = P, H
        self.embed = nn.Linear(P * 6, d)
        self.joint = mx.random.normal((17, d)) * 0.02
        self.layers = [Block(d, heads, ff) for _ in range(layers)]
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, H * 3)

    def __call__(self, x):
        B = x.shape[0]
        h = self.embed(joint_tokens(x, self.P)) + self.joint
        for blk in self.layers:
            h = blk(h)
        out = self.head(self.ln_f(h)).reshape(B, 17, self.H, 3)
        return out.transpose(0, 2, 1, 3).reshape(B, self.H, N_OUT)
