# ------------------------------------------------------------
# features.py — windows → tensors the networks can read.
#
# Per prefix frame the network gets ONE compact embedding input:
#   [Δx, Δy, …]   position relative to the last observed position (÷ scale), 0 if missing
#   image xy      optional last visible position scaled to [-1, 1] within the video frame
#   visible       1 if the ball has a valid position, 0 if missing (missing ≠ position 0!)
#   time          seconds relative to t0, ÷ prefix length (so it runs from ≈ −1 to 0)
#   racket        optional x/y displacements and visibility per keypoint on the same frame
# Target: future position − last observed position (÷ scale), for every horizon.
#
# "Normalisation" = dividing by typical sizes so numbers are around ±1 (networks
# learn better). The scales are measured on the TRAINING split only, saved, and
# reused unchanged for validation/test — never re-fitted on test data.
# ------------------------------------------------------------

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from rogernet.data.windows import last_visible

N_POSITION_DIMS = 3
N_CONTEXT_FEATURES = 2  # visibility and time relative to the cutoff
N_FEATURES = N_POSITION_DIMS + N_CONTEXT_FEATURES


@dataclass
class Normalizer:
    pos_scale: list[float]
    target_scale: list[float]
    prefix_s: float
    racket_scale: list[float] | None = None
    image_size_px: list[int] | None = None
    mask_image_position: bool = False

    @property
    def ball_features(self) -> int:
        return len(self.pos_scale) + N_CONTEXT_FEATURES + (2 if self.image_size_px else 0)

    @classmethod
    def fit(cls, w_train: dict, prefix_s: float, *, include_racket: bool = False) -> Normalizer:
        anchor = last_visible(w_train["prefix_obs"], w_train["prefix_mask"])
        rel_p = w_train["prefix_obs"] - anchor[:, None]
        rel_f = w_train["future_obs"] - anchor[:, None]
        ps = np.nanstd(rel_p[w_train["prefix_mask"]], axis=0)
        ts = np.nanstd(rel_f[w_train["future_mask"]], axis=0)
        racket_scale = None
        if include_racket:
            rel_r, visible = _racket_positions(w_train, anchor)
            if not visible.any():
                raise ValueError("No visible racket keypoints in training ball frames")
            racket_scale = np.maximum(rel_r[visible].std(axis=0), 1e-3).tolist()
        return cls([float(x) for x in np.maximum(ps, 1e-3)], [float(x) for x in np.maximum(ts, 1e-3)],
                   prefix_s, racket_scale)

    def as_dict(self) -> dict:
        values = asdict(self)
        if self.racket_scale is None:
            del values["racket_scale"]
        if self.image_size_px is None:
            del values["image_size_px"]
        if not self.mask_image_position:
            del values["mask_image_position"]
        return values


def racket_visibility(windows: dict) -> np.ndarray:
    """Expose racket keypoints only on frames where the ball is also visible."""
    return windows["prefix_racket_mask"] & windows["prefix_mask"][..., None]


def _racket_positions(windows: dict, anchor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return windows["prefix_racket"] - anchor[:, None, None, :], racket_visibility(windows)


def prefix_tensors(w: dict, norm: Normalizer) -> dict[str, torch.Tensor]:
    """Encode the observed window identically during training and live inference."""
    anchor = last_visible(w["prefix_obs"], w["prefix_mask"])
    rel = (w["prefix_obs"] - anchor[:, None]) / np.asarray(norm.pos_scale)
    m = w["prefix_mask"]
    positions = np.nan_to_num(rel) * m[..., None]
    if norm.image_size_px is not None:
        # Two translated but otherwise identical paths can approach different parts of the court.
        # Keep the last visible image position as context. Missing tokens carry no coordinates.
        frame_xy = 2 * anchor / np.asarray(norm.image_size_px) - 1
        frame_xy = np.where(m[..., None] & (not norm.mask_image_position), frame_xy[:, None], 0.0)
        positions = np.concatenate([positions, frame_xy], axis=-1)
    x = np.concatenate([positions, m[..., None].astype(float),
                        (w["prefix_t"] / norm.prefix_s)[..., None]], axis=-1)
    if norm.racket_scale is not None:
        rel_r, visible = _racket_positions(w, anchor)
        xy = np.where(visible[..., None], rel_r / np.asarray(norm.racket_scale), 0.0)
        racket = np.concatenate([xy, visible[..., None]], axis=-1)
        x = np.concatenate([x, racket.reshape(*x.shape[:2], racket.shape[2] * 3)], axis=-1)
    return {
        "x": torch.tensor(x, dtype=torch.float32),
        "mask": torch.tensor(m, dtype=torch.bool),
        "anchor": torch.tensor(anchor, dtype=torch.float64),
    }


def to_tensors(w: dict, norm: Normalizer) -> dict[str, torch.Tensor]:
    inputs = prefix_tensors(w, norm)
    anchor = inputs["anchor"].numpy().astype(w["prefix_obs"].dtype, copy=False)
    y = np.nan_to_num((w["future_obs"] - anchor[:, None]) / np.asarray(norm.target_scale))
    # Separate scoring reference (exact for simulated flights, manual labels for RacketVision).
    y_true = (w["future_true"] - anchor[:, None]) / np.asarray(norm.target_scale)
    return {**inputs, "y": torch.tensor(y, dtype=torch.float32),
            "y_mask": torch.tensor(w["future_mask"], dtype=torch.bool),
            "y_true": torch.tensor(y_true, dtype=torch.float32)}


def denormalize_positions(pred_norm: torch.Tensor, anchor: torch.Tensor, norm: Normalizer) -> np.ndarray:
    """Undo the relative-coordinate transform in the source's metres or pixels."""
    scale = torch.tensor(norm.target_scale, dtype=torch.float64)
    return (pred_norm.double().cpu() * scale + anchor[:, None]).numpy()


to_metres = denormalize_positions
