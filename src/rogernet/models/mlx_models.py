# ------------------------------------------------------------
# mlx_models.py — the SAME forecasters as rnn.py / transformer.py, written in MLX.
#
# MLX is Apple's array framework. It trains on the GPU and, on M5 chips, uses the
# Neural Accelerators inside each GPU core. Measured on this Mac it trained our
# transformer ~2–3× faster than PyTorch's mps backend (docs/benchmark.md).
#
# Design rule: identical maths to the PyTorch reference. tests/test_mlx_backend.py
# copies PyTorch weights into these models and checks the outputs agree, so the
# two implementations cannot silently drift apart.
#
#   MLXTransformerForecaster : frame embedding + [CLS] token + pre-norm encoder blocks
#                              (attention with biases, ReLU feed-forward) + final LayerNorm + head
#   MLXGRUForecaster         : 2 stacked GRU layers, last hidden state → head
# Missing frames are hidden from attention with an additive mask (−1e9 on their keys).
# ------------------------------------------------------------

from __future__ import annotations

import os

# M5 GPUs run float32 matmuls in a faster reduced-precision ("TF32") mode unless told otherwise
# (measured here: rel. error 8e-4 vs 3e-7). Default to FULL float32; opt in with MLX_ENABLE_TF32=1
# (config: train.mlx_tf32: true). Must be set before mlx is imported.
os.environ.setdefault("MLX_ENABLE_TF32", "0")

import mlx.core as mx
import numpy as np
from mlx import nn

from rogernet.models.features import N_CONTEXT_FEATURES, N_POSITION_DIMS

NEG = -1e9  # additive attention mask for missing frames ("look here with weight ~0")


class EncoderBlock(nn.Module):
    """Pre-norm transformer block, same as torch.nn.TransformerEncoderLayer(norm_first=True, ReLU)."""

    def __init__(self, d: int, heads: int, ff: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attention = nn.MultiHeadAttention(d, heads, bias=True)
        self.ln2 = nn.LayerNorm(d)
        self.linear1 = nn.Linear(d, ff)
        self.linear2 = nn.Linear(ff, d)

    def __call__(self, h, mask):
        z = self.ln1(h)
        h = h + self.attention(z, z, z, mask=mask)
        z = self.ln2(h)
        return h + self.linear2(nn.relu(self.linear1(z)))


class MLXTransformerForecaster(nn.Module):
    def __init__(self, horizon_steps: int, d_model: int = 64, heads: int = 4, layers: int = 2,
                 ff: int = 128, dropout: float = 0.0, *, position_dims: int = N_POSITION_DIMS,
                 input_features: int | None = None, racket_cross_attention: bool = False,
                 ball_features: int | None = None, readout: str = "cls", prefix_steps: int | None = None, local_motion: bool = False):
        super().__init__()
        if dropout:
            raise ValueError("dropout is not implemented in the MLX backend (Phase 1 uses 0.0)")
        self.H, self.d, self.heads = horizon_steps, d_model, heads
        self.position_dims = position_dims
        self.ball_features = position_dims + N_CONTEXT_FEATURES if ball_features is None else ball_features
        input_size = self.ball_features if input_features is None else input_features
        if readout not in ("cls", "cls_mlp", "ordered"):
            raise ValueError("readout must be cls, cls_mlp or ordered")
        if readout == "ordered" and (prefix_steps is None or prefix_steps < 1):
            raise ValueError("ordered readout requires a positive prefix_steps")
        if local_motion and (input_size != self.ball_features or racket_cross_attention):
            raise ValueError("local_motion needs position, visibility and time features only")
        self.readout = readout
        self.prefix_steps = prefix_steps
        self.local_motion = local_motion
        self.racket_cross_attention = racket_cross_attention
        self.embed = nn.Linear(self.ball_features if racket_cross_attention else input_size, d_model)
        if racket_cross_attention:
            racket_features = input_size - self.ball_features
            if racket_features <= 0 or racket_features % 3:
                raise ValueError("Racket cross-attention needs x, y and visibility per racket keypoint")
            self.racket_embed = nn.Linear(racket_features + 1, d_model)  # includes the prefix timestamp
            self.racket_attention = nn.MultiHeadAttention(d_model, heads, bias=True)
        self.cls = mx.random.normal((1, 1, d_model)) * 0.02
        self.blocks = [EncoderBlock(d_model, heads, ff) for _ in range(layers)]
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, horizon_steps * position_dims)
        # Create all optional weights after the v1 layers, preserving the default checkpoint.
        if local_motion:
            self.motion_embed = nn.Linear(position_dims + 2, d_model, bias=False)
        if readout == "ordered":
            self.frame_projection = nn.Linear(d_model, 4)
            self.readout_hidden = nn.Linear(prefix_steps * 4, d_model)
        elif readout == "cls_mlp":
            self.readout_hidden = nn.Linear(d_model, d_model)

    def _mask(self, mask):
        if mask is None:
            return None
        keep = mx.concatenate([mx.ones((mask.shape[0], 1), dtype=mx.bool_), mask], axis=1)  # [CLS] always kept
        return mx.where(keep, 0.0, NEG)[:, None, None, :]                                  # (B, 1, 1, 1+P)

    def _motion(self, x, mask):
        """Use the same previous-visible differences and rate scale as the PyTorch model."""
        visible = x[..., -2] > 0 if mask is None else mask
        slots = mx.arange(x.shape[1])[None, :]
        most_recent = mx.cummax(mx.where(visible, slots, -1), axis=1)
        previous = mx.concatenate((mx.full_like(most_recent[:, :1], -1), most_recent[:, :-1]), axis=1)
        past = mx.take_along_axis(x, mx.maximum(previous, 0)[..., None], axis=1)
        gap = x[..., -1:] - past[..., -1:]
        valid = visible[..., None] & (previous[..., None] >= 0) & (gap > 0)
        rate = mx.clip(0.2 * (x[..., :self.position_dims] - past[..., :self.position_dims])
                       / mx.maximum(gap, 1e-5), -8.0, 8.0)
        channels = mx.concatenate((rate, gap, valid.astype(x.dtype)), axis=-1)
        return mx.where(valid, channels, 0.0)

    def _tokens(self, x, mask):
        if self.racket_cross_attention:
            ball, racket = x[..., :self.ball_features], x[..., self.ball_features:]
            h = self.embed(ball)
            keypoints = mx.unflatten(racket, -1, (-1, 3))  # (batch, prefix, keypoint, x/y/visible)
            visible = keypoints[..., 2] > 0
            if mask is not None:
                visible = visible & mask[..., None]
            keys = visible.any(axis=-1)
            keypoints = mx.where(visible[..., None], keypoints, 0.0).reshape(racket.shape)
            time = mx.where(keys[..., None], ball[..., -1:], 0.0)
            tokens = self.racket_embed(mx.concatenate([keypoints, time], axis=-1))

            # Let attention run on a valid mask even with no racket tokens, then discard that row's residual.
            has_racket = keys.any(axis=-1, keepdims=True)
            key_mask = mx.where(keys | ~has_racket, 0.0, NEG)[:, None, None, :]
            update = self.racket_attention(h, tokens, tokens, mask=key_mask)
            h = h + mx.where(has_racket[..., None], update, 0.0)
        else:
            h = self.embed(x)
            if self.local_motion:
                h = h + self.motion_embed(self._motion(x, mask))
        return mx.concatenate([mx.broadcast_to(self.cls, (h.shape[0], 1, self.d)), h], axis=1)

    def __call__(self, x, mask=None):
        h, m = self._tokens(x, mask), self._mask(mask)
        for blk in self.blocks:
            h = blk(h, m)
        if self.readout == "ordered":
            if x.shape[1] != self.prefix_steps:
                raise ValueError("Input length differs from ordered readout prefix_steps")
            frames = self.frame_projection(self.norm(h[:, 1:]))
            if mask is not None:
                frames = mx.where(mask[..., None], frames, 0.0)
            summary = frames.reshape(frames.shape[0], -1)
        else:
            summary = self.norm(h[:, 0])
        if self.readout != "cls":
            summary = nn.relu(self.readout_hidden(summary))
        return self.head(summary).reshape(-1, self.H, self.position_dims)

    def attention_weights(self, x, mask=None) -> list[np.ndarray]:
        """Encoder self-attention weights (B, heads, 1+P, 1+P), for figures only."""
        h, m = self._tokens(x, mask), self._mask(mask)
        out = []
        for blk in self.blocks:
            z = blk.ln1(h)
            att = blk.attention
            q = mx.unflatten(att.query_proj(z), -1, (self.heads, -1)).transpose(0, 2, 1, 3)
            k = mx.unflatten(att.key_proj(z), -1, (self.heads, -1)).transpose(0, 2, 1, 3)
            s = (q @ k.transpose(0, 1, 3, 2)) * (q.shape[-1] ** -0.5)
            if m is not None:
                s = s + m
            out.append(np.array(mx.softmax(s, axis=-1)))
            h = blk(h, m)
        return out


class MLXGRUForecaster(nn.Module):
    def __init__(self, horizon_steps: int, hidden: int = 96, layers: int = 2, *,
                 position_dims: int = N_POSITION_DIMS, input_features: int | None = None):
        super().__init__()
        self.H = horizon_steps
        self.position_dims = position_dims
        input_size = position_dims + N_CONTEXT_FEATURES if input_features is None else input_features
        self.grus = [nn.GRU(input_size if i == 0 else hidden, hidden)
                     for i in range(layers)]
        self.head = nn.Linear(hidden, horizon_steps * position_dims)

    def __call__(self, x, mask=None):
        h = x
        for g in self.grus:
            h = g(h)                       # (B, P, hidden): all hidden states
        return self.head(h[:, -1]).reshape(-1, self.H, self.position_dims)


# ---------------------------------------------------------------- weight copy (for equivalence tests)


def load_from_torch(mlx_model: nn.Module, torch_model) -> None:
    """Copy a PyTorch TransformerForecaster / GRUForecaster's weights into the matching MLX model."""
    sd = {k: v.detach().cpu().numpy() for k, v in torch_model.state_dict().items()}
    a = lambda k: mx.array(sd[k])
    if isinstance(mlx_model, MLXTransformerForecaster):
        def copy_attention(prefix, attention):
            d = mlx_model.d
            w, b = sd[prefix + "in_proj_weight"], sd[prefix + "in_proj_bias"]
            projections = (attention.query_proj, attention.key_proj, attention.value_proj)
            for j, projection in enumerate(projections):
                projection.weight, projection.bias = mx.array(w[j * d:(j + 1) * d]), mx.array(b[j * d:(j + 1) * d])
            attention.out_proj.weight = a(prefix + "out_proj.weight")
            attention.out_proj.bias = a(prefix + "out_proj.bias")

        mlx_model.embed.weight, mlx_model.embed.bias = a("embed.weight"), a("embed.bias")
        mlx_model.cls = a("cls")
        if mlx_model.local_motion:
            mlx_model.motion_embed.weight = a("motion_embed.weight")
        for name in ("frame_projection", "readout_hidden"):
            if hasattr(mlx_model, name):
                layer = getattr(mlx_model, name)
                layer.weight, layer.bias = a(name + ".weight"), a(name + ".bias")
        if mlx_model.racket_cross_attention:
            mlx_model.racket_embed.weight = a("racket_embed.weight")
            mlx_model.racket_embed.bias = a("racket_embed.bias")
            copy_attention("racket_attention.", mlx_model.racket_attention)
        for i, blk in enumerate(mlx_model.blocks):
            p = f"encoder.layers.{i}."
            copy_attention(p + "self_attn.", blk.attention)
            for src, dst in (("linear1", blk.linear1), ("linear2", blk.linear2)):
                dst.weight, dst.bias = a(p + src + ".weight"), a(p + src + ".bias")
            for src, dst in (("norm1", blk.ln1), ("norm2", blk.ln2)):
                dst.weight, dst.bias = a(p + src + ".weight"), a(p + src + ".bias")
        mlx_model.norm.weight, mlx_model.norm.bias = a("norm.weight"), a("norm.bias")
    elif isinstance(mlx_model, MLXGRUForecaster):
        for i, g in enumerate(mlx_model.grus):
            hdim = g.hidden_size
            b_ih, b_hh = sd[f"gru.bias_ih_l{i}"], sd[f"gru.bias_hh_l{i}"]
            g.Wx, g.Wh = a(f"gru.weight_ih_l{i}"), a(f"gru.weight_hh_l{i}")
            # PyTorch keeps two bias vectors; MLX folds the r,z hidden biases into b and keeps b_hn apart
            g.b = mx.array(b_ih + np.concatenate([b_hh[:2 * hdim], np.zeros(hdim, dtype=b_hh.dtype)]))
            g.bhn = mx.array(b_hh[2 * hdim:])
    else:
        raise TypeError(type(mlx_model))
    mlx_model.head.weight, mlx_model.head.bias = a("head.weight"), a("head.bias")
