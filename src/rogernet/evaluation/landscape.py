# ------------------------------------------------------------
# landscape.py — a 2D slice through a network's loss landscape, plus the training path.
#
# A network has ~10⁵ weights, so its loss "landscape" lives in ~10⁵ dimensions. We can only
# draw a 2D SLICE: pick a centre θ* and two directions d1, d2 in weight space, then measure
#     L(α, β) = loss(θ* + α·d1 + β·d2)
# on a grid. The directions are defined explicitly (and saved), so the slice is reproducible:
#
#   centre θ*  = the weights after the LAST training step (100%)
#   d1         = θ* − θ_init: the straight line from the initial weights to the final ones.
#                α = −1 is EXACTLY the initial weights, α = 0 the final weights.
#   d2         = a random Gaussian direction, "filter-normalised" (Li et al., NeurIPS 2018):
#                each output row of a weight matrix gets the same length as that row in θ*,
#                1-D tensors (biases, layer-norm gains) are set to 0; then made exactly
#                perpendicular to d1 and rescaled to the same length as d1, so one unit on
#                either axis is the same distance in weight space.
#
# The optimisation path: every saved snapshot θ_k is projected onto the plane,
#     α_k = ⟨θ_k − θ*, d1⟩ / ‖d1‖²,  β_k = ⟨θ_k − θ*, d2⟩ / ‖d2‖²,
# and we record how much of θ_k − θ* lies OUTSIDE the plane (off-plane fraction). The path's
# own loss is measured at the TRUE θ_k, which can differ from the slice's height at (α_k, β_k).
# A slice is not the whole landscape: a valley here may be a ridge in a direction we did not draw.
# ------------------------------------------------------------

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch import nn


def directions(model: nn.Module, theta_init: np.ndarray, theta_final: np.ndarray, seed: int
               ) -> tuple[np.ndarray, np.ndarray, dict]:
    d1 = (theta_final - theta_init).astype(np.float64)
    rng = np.random.default_rng(seed)
    parts, o = [], 0
    for p in (p for p in model.parameters() if p.requires_grad):
        k = p.numel()
        th = theta_final[o:o + k].reshape(p.shape).astype(np.float64)
        r = rng.standard_normal(p.shape)
        if p.dim() <= 1:
            r = np.zeros(p.shape)                                     # biases / norms: not perturbed
        else:
            rows_r = r.reshape(p.shape[0], -1)
            rows_t = th.reshape(p.shape[0], -1)
            nr = np.linalg.norm(rows_r, axis=1, keepdims=True) + 1e-12
            r = (rows_r / nr * np.linalg.norm(rows_t, axis=1, keepdims=True)).reshape(p.shape)
        parts.append(r.reshape(-1))
        o += k
    d2 = np.concatenate(parts)
    d2 = d2 - (d2 @ d1) / (d1 @ d1) * d1                                # Gram–Schmidt: d2 ⊥ d1
    d2 *= np.linalg.norm(d1) / (np.linalg.norm(d2) + 1e-30)
    info = {"centre": "final weights (after the last training step)",
            "d1": "theta_final - theta_init (alpha=-1 is the initial weights)",
            "d2": "random Gaussian, filter-normalised to theta_final rows, 1-D tensors zeroed, "
                  "orthogonalised to d1, rescaled to |d1|",
            "seed": seed, "norm_d1": float(np.linalg.norm(d1)), "norm_d2": float(np.linalg.norm(d2)),
            "cos_d1_d2": float(d1 @ d2 / (np.linalg.norm(d1) * np.linalg.norm(d2)))}
    return d1, d2, info


def project(snaps: np.ndarray, centre: np.ndarray, d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
    """(K, 3): α, β and off-plane fraction ‖residual‖/‖θ_k − θ*‖ for each snapshot."""
    delta = snaps.astype(np.float64) - centre
    a = delta @ d1 / (d1 @ d1)
    b = delta @ d2 / (d2 @ d2)
    resid = delta - a[:, None] * d1 - b[:, None] * d2
    dn = np.linalg.norm(delta, axis=1)
    off = np.where(dn > 0, np.linalg.norm(resid, axis=1) / np.maximum(dn, 1e-30), 0.0)
    return np.stack([a, b, off], axis=1)


@torch.no_grad()
def grid(model: nn.Module, loss_at: Callable[[], dict[str, float]], centre: np.ndarray, d1: np.ndarray,
         d2: np.ndarray, alphas: np.ndarray, betas: np.ndarray) -> dict[str, np.ndarray]:
    """Evaluate every loss term on the (β rows, α columns) grid. Restores nothing: caller reloads weights."""
    from rogernet.training.diagnostics import load_flat
    out: dict[str, np.ndarray] = {}
    for i, b in enumerate(betas):
        for j, a in enumerate(alphas):
            load_flat(model, torch.tensor(centre + a * d1 + b * d2, dtype=torch.float32))
            for k, v in loss_at().items():
                out.setdefault(k, np.zeros((len(betas), len(alphas))))[i, j] = v
    return out
