# ------------------------------------------------------------
# rogernet — main Python package for the RogerNet project.
#
# Layout (add new modules here as the project grows):
#   See AGENTS.md "Layout" for the full module map (acquisition, video, physics, data,
#   models [PyTorch + MLX], training [train.py, train_mlx.py], evaluation, plotting, experiments).
# ------------------------------------------------------------

import os

# Apple M5 GPUs run float32 matmuls in a reduced-precision "TF32" mode in MLX unless told otherwise
# (measured: rel. error 8e-4 vs 3e-7). This package runs BEFORE any rogernet submodule imports mlx,
# so full float32 is the default everywhere; opt in with MLX_ENABLE_TF32=1 / config train.mlx_tf32.
os.environ.setdefault("MLX_ENABLE_TF32", "0")

from rogernet.device import get_device

__all__ = ["get_device"]
