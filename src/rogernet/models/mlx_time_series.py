# MLX versions of the two time-series baselines in models/time_series.py.
from __future__ import annotations

import mlx.core as mx
from mlx import nn


class MLXInvertedTransformer(nn.Module):
    def __init__(
        self, horizon_steps, *, prefix_steps, input_features, position_dims, d_model, heads, ff
    ):
        super().__init__()
        self.position_dims = position_dims
        self.embed = nn.Linear(prefix_steps, d_model)
        self.feature_id = mx.random.normal((input_features, d_model)) * 0.02
        self.block = nn.TransformerEncoderLayer(
            d_model, heads, ff, dropout=0.0, activation=nn.gelu, norm_first=False
        )
        self.block.attention = nn.MultiHeadAttention(d_model, heads, bias=True)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, horizon_steps)

    def __call__(self, x, mask=None):
        tokens = self.embed(x.swapaxes(1, 2)) + self.feature_id
        encoded = self.norm(self.block(tokens, mask=None))
        return self.head(encoded[:, : self.position_dims]).swapaxes(1, 2)


class MLXMixerBlock(nn.Module):
    def __init__(self, prefix_steps, input_features, width):
        super().__init__()
        self.time_in = nn.Linear(prefix_steps, width)
        self.time_out = nn.Linear(width, prefix_steps)
        self.feature_in = nn.Linear(input_features, width)
        self.feature_out = nn.Linear(width, input_features)

    def __call__(self, x):
        by_feature = x.swapaxes(1, 2)
        mixed = by_feature + self.time_out(nn.relu(self.time_in(by_feature)))
        by_time = mixed.swapaxes(1, 2)
        return by_time + self.feature_out(nn.relu(self.feature_in(by_time)))


class MLXTSMixer(nn.Module):
    def __init__(
        self, horizon_steps, *, prefix_steps, input_features, position_dims, width, layers
    ):
        super().__init__()
        self.position_dims = position_dims
        self.blocks = [MLXMixerBlock(prefix_steps, input_features, width) for _ in range(layers)]
        self.head = nn.Linear(prefix_steps, horizon_steps)

    def __call__(self, x, mask=None):
        for block in self.blocks:
            x = block(x)
        encoded = x.swapaxes(1, 2)
        return self.head(encoded[:, : self.position_dims]).swapaxes(1, 2)
