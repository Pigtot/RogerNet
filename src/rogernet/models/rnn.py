# ------------------------------------------------------------
# rnn.py — a small GRU forecaster.
#
# A GRU (gated recurrent unit) reads the prefix one frame at a time and
# keeps a running "memory" vector. After the last frame, a linear layer
# turns that memory into all future displacements at once.
# Missing frames are still read (their 'visible' flag is 0), so the GRU
# knows time passed without a detection.
# ------------------------------------------------------------

from __future__ import annotations

import torch
from torch import nn

from rogernet.models.features import N_CONTEXT_FEATURES, N_POSITION_DIMS


class GRUForecaster(nn.Module):
    def __init__(self, horizon_steps: int, hidden: int = 96, layers: int = 2, *,
                 position_dims: int = N_POSITION_DIMS, input_features: int | None = None):
        super().__init__()
        self.H = horizon_steps
        self.position_dims = position_dims
        input_size = position_dims + N_CONTEXT_FEATURES if input_features is None else input_features
        self.gru = nn.GRU(input_size, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, horizon_steps * position_dims)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        out, _ = self.gru(x)                       # (B, P, hidden)
        return self.head(out[:, -1]).view(-1, self.H, self.position_dims)
