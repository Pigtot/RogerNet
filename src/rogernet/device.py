# ------------------------------------------------------------
# device.py — choose where tensors and models should run.
#
# On Apple Silicon Macs PyTorch uses the "mps" backend (Metal
# Performance Shaders) to run on the GPU. Always call
# get_device() instead of hard-coding "cuda" or "cpu" so the
# same code works on Mac, NVIDIA machines and CPU-only CI.
# ------------------------------------------------------------

import torch


def get_device() -> torch.device:
    """Return the fastest available device: mps > cuda > cpu."""
    # Apple Silicon GPU (M1/M2/M3/M4...)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    # NVIDIA GPU (e.g. a Linux training box)
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Fallback: works everywhere, slowest
    return torch.device("cpu")
