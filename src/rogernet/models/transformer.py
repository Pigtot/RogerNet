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
                 input_features: int | None = None, racket_cross_attention: bool = False):
        super().__init__()
        self.H = horizon_steps
        self.position_dims = position_dims
        self.ball_features = position_dims + N_CONTEXT_FEATURES
        input_size = self.ball_features if input_features is None else input_features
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
        return torch.cat([self.cls.expand(len(h), -1, -1), h], dim=1)  # (B, 1+P, d)

    def encode(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Summary vector of the observed prefix: the final [CLS] token, (B, d). Reused by the PINN."""
        h = self._tokens(x, mask)
        pad = None
        if mask is not None:  # True = ignore; the [CLS] slot is always kept
            keep = torch.cat([torch.ones_like(mask[:, :1]), mask], dim=1)
            pad = ~keep
        h = self.encoder(h, src_key_padding_mask=pad)
        return self.norm(h[:, 0])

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
