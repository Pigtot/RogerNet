# ------------------------------------------------------------
# transformer.py — a small transformer forecaster.
#
# Words:
#   token      = one prefix frame turned into a vector (the "frame embedding")
#   attention  = each token computes how much to "look at" every other token,
#                then mixes their information with those weights
#   [CLS]      = an extra learned token whose final vector summarises the whole
#                prefix; a linear head turns it into all future displacements
#
# Missing frames are hidden from attention (key padding mask), so a missing
# detection can never be mistaken for a real position. Their absence is still
# visible through the time features of the frames that remain.
# Attention may look at the whole observed prefix (all of it is ≤ t0); the
# future never enters the input, so no causal mask is needed for this direct
# multi-horizon setup. Sizes are deliberately small (brief cap: <10M params).
# Optional cross-attention lets each ball token look up visible racket tokens
# before the regular encoder summarizes the prefix.
# ------------------------------------------------------------

from __future__ import annotations

import torch
from torch import nn

from rogernet.models.features import N_CONTEXT_FEATURES, N_POSITION_DIMS


class TransformerForecaster(nn.Module):
    def __init__(self, horizon_steps: int, d_model: int = 64, heads: int = 4, layers: int = 2,
                 ff: int = 128, dropout: float = 0.0, *, position_dims: int = N_POSITION_DIMS,
                 input_features: int | None = None, racket_cross_attention: bool = False,
                 ball_features: int | None = None, readout: str = "cls", prefix_steps: int | None = None, local_motion: bool = False):
        super().__init__()
        self.H = horizon_steps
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
            self.racket_attention = nn.MultiheadAttention(d_model, heads, batch_first=True)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout=dropout, batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, horizon_steps * position_dims)
        nn.init.normal_(self.cls, std=0.02)
        # Create all optional weights after the v1 layers, preserving the default checkpoint.
        if local_motion:
            self.motion_embed = nn.Linear(position_dims + 2, d_model, bias=False)
        if readout == "ordered":
            self.frame_projection = nn.Linear(d_model, 4)
            self.readout_hidden = nn.Linear(prefix_steps * 4, d_model)
        elif readout == "cls_mlp":
            self.readout_hidden = nn.Linear(d_model, d_model)

    def _motion(self, x, mask):
        """Each token uses only its previous visible mark within this observed prefix."""
        visible = x[..., -2] > 0 if mask is None else mask
        slots = torch.arange(x.shape[1], device=x.device)
        # Argmax over strictly earlier visible slots. Fixed short prefixes make this
        # inexpensive and the same operation is supported by the Core ML exporter.
        eligible = (slots[None, :] < slots[:, None]) & visible[:, None, :]
        previous = torch.where(eligible, slots, -1).amax(dim=-1)
        past = x.gather(1, previous.clamp_min(0)[..., None].expand_as(x))
        gap = x[..., -1:] - past[..., -1:]
        valid = visible[..., None] & (previous[..., None] >= 0) & (gap > 0)
        # Convert rate to a typical one-fifth-prefix displacement and cap extreme values.
        rate = (0.2 * (x[..., :self.position_dims] - past[..., :self.position_dims])
                / gap.clamp_min(1e-5)).clamp(-8.0, 8.0)
        channels = torch.cat((rate, gap, valid.to(x.dtype)), dim=-1)
        return torch.where(valid, channels, 0.0)

    def _tokens(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if self.racket_cross_attention:
            ball, racket = x[..., :self.ball_features], x[..., self.ball_features:]
            h = self.embed(ball)
            keypoints = racket.unflatten(-1, (-1, 3))  # (batch, prefix, keypoint, x/y/visible)
            visible = keypoints[..., 2] > 0
            if mask is not None:
                visible = visible & mask[..., None]
            keys = visible.any(dim=-1)
            keypoints = torch.where(visible[..., None], keypoints, 0.0).flatten(-2)
            time = torch.where(keys[..., None], ball[..., -1:], 0.0)
            tokens = self.racket_embed(torch.cat([keypoints, time], dim=-1))

            # Let attention run on a valid mask even with no racket tokens, then discard that row's residual.
            has_racket = keys.any(dim=-1, keepdim=True)
            padding = ~(keys | ~has_racket)
            update, _ = self.racket_attention(h, tokens, tokens, key_padding_mask=padding, need_weights=False)
            h = h + torch.where(has_racket[..., None], update, 0.0)
        else:
            h = self.embed(x)
            if self.local_motion:
                h = h + self.motion_embed(self._motion(x, mask))
        return torch.cat([self.cls.expand(len(h), -1, -1), h], dim=1)  # (B, 1+P, d)

    def encode(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """A vector of width d for the observed prefix. The PINN uses the default CLS readout."""
        h = self._tokens(x, mask)
        pad = None
        if mask is not None:  # True = ignore; the [CLS] slot is always kept
            keep = torch.cat([torch.ones_like(mask[:, :1]), mask], dim=1)
            pad = ~keep
        return self.readout_summary(self.encoder(h, src_key_padding_mask=pad), mask)

    def readout_summary(self, h, mask):
        if self.readout == "ordered":
            if h.shape[1] != self.prefix_steps + 1:
                raise ValueError("Input length differs from ordered readout prefix_steps")
            frames = self.frame_projection(self.norm(h[:, 1:]))
            if mask is not None:
                frames = torch.where(mask[..., None], frames, 0.0)
            summary = frames.flatten(start_dim=1)
        else:
            summary = self.norm(h[:, 0])
        if self.readout != "cls":
            summary = torch.relu(self.readout_hidden(summary))
        return summary

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.encode(x, mask)).view(-1, self.H, self.position_dims)

    @torch.no_grad()
    def attention_weights(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> list[torch.Tensor]:
        """Encoder self-attention weights (B, heads, 1+P, 1+P), for figures only."""
        h = self._tokens(x, mask)
        pad = None if mask is None else ~torch.cat([torch.ones_like(mask[:, :1]), mask], dim=1)
        out = []
        for layer in self.encoder.layers:
            z = layer.norm1(h)
            _, w = layer.self_attn(z, z, z, key_padding_mask=pad, need_weights=True,
                                   average_attn_weights=False)
            out.append(w)
            h = layer(h, src_key_padding_mask=pad)
        return out
