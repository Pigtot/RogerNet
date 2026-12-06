# MLX twin of the image-space joint-token transformer; the named weights match the PyTorch implementation.
import mlx.core as mx
from mlx import nn

from rogernet.models.player_pose import HORIZONS, JOINTS, STEPS
from rogernet.rally.nets_mlx import Block


class MLXPlayerPoseTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(STEPS * 3, 32)
        self.identity = mx.random.normal((len(JOINTS), 32)) * 0.04
        self.block = Block(32, 4, 64)
        self.norm = nn.LayerNorm(32)
        self.readout = nn.Linear(32, len(HORIZONS) * 2)

    def __call__(self, observations):
        tokens = self.embed(observations) + self.identity
        delta = self.readout(self.norm(self.block(tokens)))
        latest = observations[:, :, None, -3:-1]
        return (latest + delta.reshape(-1, len(JOINTS), len(HORIZONS), 2)).transpose(0, 2, 1, 3)
