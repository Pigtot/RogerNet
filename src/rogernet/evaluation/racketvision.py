# Score visible human ball labels and compare matched inputs on the same video windows.

from __future__ import annotations

import numpy as np

from rogernet.evaluation.metrics import cluster_bootstrap_mean, step_errors


def _mean_and_interval(values, groups, n_boot, seed):
    n_matches = len(np.unique(groups))
    if n_matches > 1:
        return (*cluster_bootstrap_mean(values, groups, n_boot=n_boot, seed=seed), n_matches)
    return (float(values.mean()) if len(values) else None), None, None, n_matches


def score_forecasts(predictions: dict, heldout: dict, horizons: np.ndarray, seed: int,
                    n_boot: int) -> list[dict]:
    rows = []
    for method, forecast in predictions.items():
        if not np.isfinite(forecast).all():
            raise FloatingPointError(f"{method} produced a non-finite forecast")
        errors = step_errors(forecast, heldout["future_true"])
        for j, horizon in enumerate(horizons):
            supported = heldout["future_mask"][:, j]
            error = errors[supported, j]
            mean, lo, hi, n_matches = _mean_and_interval(
                error, heldout["match_id"][supported], n_boot, seed
            )
            rows.append({
                "method": method,
                "horizon_s": float(horizon),
                "mean_error_px": mean,
                "ci_low_px": lo,
                "ci_high_px": hi,
                "median_error_px": float(np.median(error)) if len(error) else None,
                "n_targets": int(supported.sum()),
                "n_matches": n_matches,
                "n_eligible_windows": len(supported),
                "max_abs_offset_s": float(np.abs(heldout["target_offset_s"][supported, j]).max())
                if len(error) else None,
            })
    return rows


def paired_effect(pairs: dict, heldout: dict, horizons: np.ndarray, available: np.ndarray,
                  seed: int, n_boot: int) -> list[dict]:
    """Resample whole match IDs after subtracting paired errors for the same target."""
    rows = []
    truth = heldout["future_true"]
    for name, (reference, alternative) in pairs.items():
        delta = step_errors(alternative, truth) - step_errors(reference, truth)
        for j, horizon in enumerate(horizons):
            scored = heldout["future_mask"][:, j]
            for subset, mask in (("All scored windows", scored), ("Racket visible", scored & available)):
                mean, lo, hi, n_matches = _mean_and_interval(
                    delta[mask, j], heldout["match_id"][mask], n_boot, seed
                )
                rows.append({
                    "model": name,
                    "horizon_s": float(horizon),
                    "subset": subset,
                    "mean_delta_px": mean,
                    "ci_low_px": lo,
                    "ci_high_px": hi,
                    "n_targets": int(mask.sum()),
                    "n_matches": n_matches,
                })
    return rows
