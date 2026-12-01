# Time-series baselines for the sparse ball-track forecasting benchmark (PyTorch).
from __future__ import annotations

import torch
from torch import nn


class InvertedTransformer(nn.Module):
    """iTransformer adaptation: each feature's observed history becomes one token."""

    def __init__(
        self, horizon_steps, *, prefix_steps, input_features, position_dims, d_model, heads, ff
    ):
        super().__init__()
        self.position_dims = position_dims
        self.embed = nn.Linear(prefix_steps, d_model)
        # A learned label distinguishes x, y, visibility and elapsed time.
        self.feature_id = nn.Parameter(torch.randn(input_features, d_model) * 0.02)
        self.block = nn.TransformerEncoderLayer(
            d_model, heads, ff, batch_first=True, activation="gelu", dropout=0.0
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, horizon_steps)

    def forward(self, x, mask=None):
        tokens = self.embed(x.transpose(1, 2)) + self.feature_id
        encoded = self.norm(self.block(tokens))
        return self.head(encoded[:, : self.position_dims]).transpose(1, 2)


class MixerBlock(nn.Module):
    def __init__(self, prefix_steps, input_features, width):
        super().__init__()
        self.time_in = nn.Linear(prefix_steps, width)
        self.time_out = nn.Linear(width, prefix_steps)
        self.feature_in = nn.Linear(input_features, width)
        self.feature_out = nn.Linear(width, input_features)

    def forward(self, x):
        by_feature = x.transpose(1, 2)
        mixed = by_feature + self.time_out(torch.relu(self.time_in(by_feature)))
        by_time = mixed.transpose(1, 2)
        return by_time + self.feature_out(torch.relu(self.feature_in(by_time)))


class TSMixer(nn.Module):
    """Mix observations across time, then mix the features recorded at each time."""

    def __init__(
        self, horizon_steps, *, prefix_steps, input_features, position_dims, width, layers
    ):
        super().__init__()
        self.position_dims = position_dims
        self.blocks = nn.Sequential(
            *(MixerBlock(prefix_steps, input_features, width) for _ in range(layers))
        )
        self.head = nn.Linear(prefix_steps, horizon_steps)

    def forward(self, x, mask=None):
        # Visibility and timestamps are already encoded in x, including missing rows.
        encoded = self.blocks(x).transpose(1, 2)
        return self.head(encoded[:, : self.position_dims]).transpose(1, 2)
