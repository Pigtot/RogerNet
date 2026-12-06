# Joint-token transformer for future image-space body shape. Each token is one joint's observed history.
import torch
from torch import nn

from rogernet.rally.nets_torch import Block

JOINTS = (
    "nose",
    "neck",
    "root",
    "leftShoulder",
    "leftElbow",
    "leftWrist",
    "rightShoulder",
    "rightElbow",
    "rightWrist",
    "leftHip",
    "leftKnee",
    "leftAnkle",
    "rightHip",
    "rightKnee",
    "rightAnkle",
)
HORIZONS = (0.5, 1.0, 3.0)
STEPS = 6


class PlayerPoseTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(STEPS * 3, 32)
        self.identity = nn.Parameter(torch.randn(len(JOINTS), 32) * 0.04)
        self.block = Block(32, 4, 64)
        self.norm = nn.LayerNorm(32)
        self.readout = nn.Linear(32, len(HORIZONS) * 2)
        # The initial forecast keeps each joint in its last observed pose relative to the feet.
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, observations):
        tokens = self.embed(observations) + self.identity
        delta = self.readout(self.norm(self.block(tokens)))
        latest = observations[:, :, None, -3:-1]
        return (latest + delta.reshape(-1, len(JOINTS), len(HORIZONS), 2)).transpose(1, 2)
