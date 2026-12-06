# A fully convolutional tennis-ball heatmap for RGB-like color and two earlier motion samples.
from __future__ import annotations

import torch
from torch import nn


class BallHeatmap(nn.Module):
    """One score per two image pixels, with a context branch for shoes and court lines."""

    def __init__(self):
        super().__init__()
        self.first = nn.Conv2d(5, 16, 5, stride=2, padding=2)
        self.local = nn.Conv2d(16, 24, 3, padding=1)
        self.down = nn.Conv2d(24, 32, 3, stride=2, padding=1)
        self.context = nn.Conv2d(32, 32, 3, padding=2, dilation=2)
        self.wide = nn.Conv2d(32, 32, 3, padding=3, dilation=3)
        self.merge = nn.Conv2d(56, 24, 3, padding=1)
        self.score = nn.Conv2d(24, 1, 1)

    def forward(self, image):
        local = self.local(self.first(image).relu()).relu()
        context = self.context(self.down(local).relu()).relu()
        context = self.wide(context).relu()
        context = nn.functional.interpolate(context, scale_factor=2.0, mode="nearest")
        if context.shape[2:] != local.shape[2:]:
            context = context[:, :, : local.shape[2], : local.shape[3]]
        return self.score(self.merge(torch.cat((local, context), dim=1)).relu())[:, 0]


def mlx_heatmap():
    import mlx.core as mx
    import mlx.nn as mn

    class MLXBallHeatmap(mn.Module):
        def __init__(self):
            super().__init__()
            self.first = mn.Conv2d(5, 16, 5, stride=2, padding=2)
            self.local = mn.Conv2d(16, 24, 3, padding=1)
            self.down = mn.Conv2d(24, 32, 3, stride=2, padding=1)
            self.context = mn.Conv2d(32, 32, 3, padding=2, dilation=2)
            self.wide = mn.Conv2d(32, 32, 3, padding=3, dilation=3)
            self.merge = mn.Conv2d(56, 24, 3, padding=1)
            self.score = mn.Conv2d(24, 1, 1)

        def __call__(self, image):
            local = mn.relu(self.local(mn.relu(self.first(image))))
            context = mn.relu(self.context(mn.relu(self.down(local))))
            context = mn.relu(self.wide(context))
            up = mx.repeat(mx.repeat(context, 2, axis=1), 2, axis=2)
            up = up[:, : local.shape[1], : local.shape[2], :]
            return self.score(mn.relu(self.merge(mx.concatenate((local, up), axis=-1))))[..., 0]

    return MLXBallHeatmap()
