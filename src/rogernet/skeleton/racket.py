# ------------------------------------------------------------
# racket.py — a rigid tennis racket attached to the hand.
#
# Geometry [Choice, typical adult racket]: total length 0.685 m (ITF limit 73.7 cm), oval head
# 0.33 m long × 0.25 m wide, head centre 0.525 m from the butt. The butt (end of the handle) sits
# at the dominant WRIST joint, as in Vid2Player3D ("attaching the end of the racket's handle to
# the character's wrist joint"). So the racket can never float away from the hand: it is placed
# FROM the wrist, never predicted on its own.
#
# Orientation = rotation matrix R with columns
#   a = shaft direction (butt → tip),  n = string-bed normal (the way the hitting face points),
#   b = a × n (across the head).
# Stored three ways: the matrix, a unit quaternion (w, x, y, z; sign fixed so w ≥ 0), and the
# continuous 6D representation (a, n) of Zhou et al. 2019, which is what a network should predict
# (it has no jumps, unlike Euler angles or quaternion sign flips).
# ------------------------------------------------------------

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class RacketModel:
    length_m: float = 0.685
    head_centre_m: float = 0.525      # from the butt along the shaft
    head_half_len_m: float = 0.165    # along the shaft
    head_half_wid_m: float = 0.125    # across the head
    throat_m: float = 0.36            # where the handle meets the head frame
    grip2_m: float = 0.10             # 2nd hand (two-handed backhand) this far above the butt

    def as_dict(self) -> dict:
        return asdict(self)


def frame_from_6d(a: np.ndarray, n: np.ndarray) -> np.ndarray:
    """6D (shaft, normal guess) → orthonormal R = [a, n, a×n] by Gram–Schmidt. Works on (..., 3)."""
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    n = n - np.sum(n * a, axis=-1, keepdims=True) * a
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    b = np.cross(a, n)
    return np.stack([a, n, b], axis=-1)


def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    """(..., 3, 3) rotation → (..., 4) unit quaternion (w, x, y, z) with w ≥ 0."""
    R = np.asarray(R, float)
    flat = R.reshape(-1, 3, 3)
    out = np.empty((len(flat), 4))
    for i, m in enumerate(flat):
        tr = np.trace(m)
        if tr > 0:
            s = 2.0 * np.sqrt(tr + 1.0)
            q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        else:
            k = int(np.argmax(np.diag(m)))
            i1, i2 = (k + 1) % 3, (k + 2) % 3
            s = 2.0 * np.sqrt(1.0 + m[k, k] - m[i1, i1] - m[i2, i2])
            q = [0.0, 0.0, 0.0, 0.0]
            q[0] = (m[i2, i1] - m[i1, i2]) / s
            q[1 + k] = 0.25 * s
            q[1 + i1] = (m[i1, k] + m[k, i1]) / s
            q[1 + i2] = (m[i2, k] + m[k, i2]) / s
        q = np.asarray(q)
        q = q / np.linalg.norm(q)
        out[i] = q if q[0] >= 0 else -q
    return out.reshape(R.shape[:-2] + (4,))


def matrix_from_quat(q: np.ndarray) -> np.ndarray:
    """(..., 4) quaternion (w, x, y, z) → (..., 3, 3) rotation."""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def angular_velocity(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """World-frame angular velocity (rad/s) from a rotation sequence, by central differences of
    Ṙ Rᵀ = [ω]×. (Offline analysis of a finished sequence, so central differences are fine here;
    a causal model input would have to use backward differences.)"""
    dR = np.gradient(R, t, axis=0)
    W = np.einsum("tij,tkj->tik", dR, R)
    W = 0.5 * (W - np.swapaxes(W, 1, 2))               # keep the skew-symmetric part
    return np.stack([W[:, 2, 1], W[:, 0, 2], W[:, 1, 0]], axis=-1)


def racket_points(butt: np.ndarray, R: np.ndarray, rm: RacketModel, n_rim: int = 28) -> dict[str, np.ndarray]:
    """Drawing geometry for one racket: handle segment, head rim (closed loop), head centre."""
    a, n, b = R[:, 0], R[:, 1], R[:, 2]
    c = butt + rm.head_centre_m * a
    th = np.linspace(0, 2 * np.pi, n_rim + 1)
    rim = c + np.outer(np.cos(th) * rm.head_half_len_m, a) + np.outer(np.sin(th) * rm.head_half_wid_m, b)
    throat = butt + rm.throat_m * a
    return {"handle": np.stack([butt, throat]), "rim": rim, "centre": c, "normal_tip": c + 0.12 * n}
