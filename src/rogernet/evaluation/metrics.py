# ------------------------------------------------------------
# metrics.py — how wrong is a forecast, in metres?
#
#   error e(h)  = straight-line distance between predicted and TRUE position
#                 at future time h (synthetic data: truth is exact)
#   ADE@h       = Average Displacement Error: mean of e over all steps up to h
#                 ("on average along the way, how far off?")
#   FDE@h       = Final Displacement Error: e at exactly h
#                 ("how far off at the end?")
#
# Uncertainty: windows from the same flight are not independent, so the
# bootstrap resamples whole TRAJECTORIES (cluster bootstrap) to get a 95%
# interval for the mean. It describes variation across flights in THIS
# synthetic test set, not real-match performance.
# ------------------------------------------------------------

from __future__ import annotations

import numpy as np


def step_errors(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """(W, H) Euclidean error per window and future step."""
    return np.linalg.norm(pred - truth, axis=-1)


def ade_fde(err: np.ndarray, h_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-window ADE and FDE up to (and at) step index h_index (0-based)."""
    return err[:, : h_index + 1].mean(axis=1), err[:, h_index]


def cluster_bootstrap_mean(values: np.ndarray, clusters: np.ndarray, n_boot: int = 1000,
                           seed: int = 0) -> tuple[float, float, float]:
    """Mean of `values` and a 95% interval, resampling whole clusters (trajectories)."""
    uniq, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(uniq))
    counts = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    return float(values.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def curve_with_ci(err: np.ndarray, clusters: np.ndarray, n_boot: int = 500, seed: int = 0) -> np.ndarray:
    """(H, 3): mean error per step with 95% cluster-bootstrap interval."""
    return np.array([cluster_bootstrap_mean(err[:, h], clusters, n_boot, seed) for h in range(err.shape[1])])
