# ------------------------------------------------------------
# windows.py — cut mocap takes into (past second → next second) examples, causally.
#
# 1. 100 Hz → 50 Hz by keeping every 2nd frame (no filtering; the same rate as the ball models).
# 2. Folds hold out PEOPLE: 16 players → 4 groups of 4. In fold f, group f is the test set,
#    2 other players are validation (checkpoint choice), the rest train. Every player is tested
#    exactly once across the 4 folds; nobody is ever in two roles inside one fold.
# 3. A window = prefix (1.0 s, times ≤ t0) + future (1.0 s). Body-centred frame, built from the
#    cutoff frame t0 ONLY (causal): origin = pelvis at t0 on the floor plane (x, y; z kept, so
#    height above the floor stays meaningful), rotated about z so the hips face +x at t0.
#    The same transform is applied to the prefix and to the future targets.
# 4. Data-quality rule (declared, applied to every method alike): skip windows that contain a
#    frame where any joint moves faster than 25 m/s (isolated marker glitches; counted in the
#    run's audit). Nothing is smoothed or repaired.
# ------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rogernet.motion.mocap import MocapTake
from rogernet.skeleton.body import J

GLITCH_M_S = 25.0


@dataclass(frozen=True)
class MotionWindowSpec:
    fps: float = 50.0
    prefix_s: float = 1.0
    horizon_s: float = 1.0
    stride_s: float = 0.1

    def steps(self) -> tuple[int, int, int]:
        return (
            round(self.prefix_s * self.fps),
            round(self.horizon_s * self.fps),
            max(1, round(self.stride_s * self.fps)),
        )


def people_folds(players: list[str], seed: int, n_folds: int = 4, n_val: int = 2) -> list[dict]:
    """Leave-people-out folds: [{"train": [...], "val": [...], "test": [...]}]."""
    rng = np.random.default_rng([seed, 11])
    perm = [players[i] for i in rng.permutation(len(players))]
    groups = [perm[f::n_folds] for f in range(n_folds)]
    folds = []
    for f in range(n_folds):
        rest = [p for p in perm if p not in groups[f]]
        val = [
            rest[i]
            for i in sorted(
                np.random.default_rng([seed, 12, f]).choice(len(rest), n_val, replace=False)
            )
        ]
        folds.append(
            {
                "train": sorted(p for p in rest if p not in val),
                "val": sorted(val),
                "test": sorted(groups[f]),
            }
        )
    return folds


def canonical_transform(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """From ONE frame (17, 3): (origin (3,), rotation (3, 3)) mapping world → body-centred."""
    pel = frame[J["pelvis"]]
    h = frame[J["r_hip"]] - frame[J["l_hip"]]
    fwd = np.cross([0.0, 0.0, 1.0], h)  # left hip on +y, right on −y → facing +x
    yaw = np.arctan2(fwd[1], fwd[0])
    c, s = np.cos(-yaw), np.sin(-yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return np.array([pel[0], pel[1], 0.0]), R


def make_windows(
    takes: list[MocapTake], players: list[str], spec: MotionWindowSpec
) -> dict[str, np.ndarray]:
    P, H, S = spec.steps()
    keep = set(players)
    out: dict[str, list] = {k: [] for k in ("prefix", "future", "take", "player", "stroke", "t0_s")}
    skipped = 0
    for ti, t in enumerate(takes):
        if t.player not in keep:
            continue
        step = round(t.fps / spec.fps)
        speed = (
            np.linalg.norm(np.diff(t.joints, axis=0), axis=-1).max(1) * t.fps
        )  # (T-1,) at 100 Hz
        bad = np.concatenate([[False], speed > GLITCH_M_S])
        x = t.joints[::step]
        bad_ds = np.array([bad[i * step : (i + 1) * step].any() for i in range(len(x))])
        for c in range(P - 1, len(x) - H, S):
            if bad_ds[c - P + 1 : c + H + 1].any():
                skipped += 1
                continue
            o, R = canonical_transform(x[c])
            seg = (x[c - P + 1 : c + H + 1] - o) @ R.T
            out["prefix"].append(seg[:P])
            out["future"].append(seg[P:])
            out["take"].append(ti)
            out["player"].append(t.player)
            out["stroke"].append(t.stroke)
            out["t0_s"].append(c / spec.fps)
    res = {k: np.asarray(v) for k, v in out.items()}
    res["prefix"] = res["prefix"].astype(np.float32).reshape(-1, P, 17, 3)
    res["future"] = res["future"].astype(np.float32).reshape(-1, H, 17, 3)
    res["skipped_glitch_windows"] = np.array(skipped)
    return res


def inputs(w: dict, spec: MotionWindowSpec) -> np.ndarray:
    """(W, P, 103) per-frame tokens: 17 joint positions (51) + their frame-to-frame velocities in
    m/s ÷ 10 (51; zero for the first frame) + time relative to t0 ÷ prefix length."""
    p = w["prefix"]
    W, P = p.shape[:2]
    vel = np.concatenate([np.zeros_like(p[:, :1]), np.diff(p, axis=1)], axis=1) * spec.fps / 10.0
    t = np.broadcast_to((np.arange(-P + 1, 1) / (P - 1))[None, :, None], (W, P, 1))
    return np.concatenate([p.reshape(W, P, -1), vel.reshape(W, P, -1), t], axis=-1).astype(
        np.float32
    )


def mirror(w: dict) -> dict:
    """Left↔right mirror image of every window (y → −y, left joints ↔ right joints).

    A right-handed forehand becomes a left-handed forehand: still real human motion, just reflected.
    Used ONLY to enlarge the TRAINING set (ablation); validation and test windows are never mirrored.
    """
    from rogernet.skeleton.body import JOINTS

    swap = [
        JOINTS.index(j.replace("l_", "#").replace("r_", "l_").replace("#", "r_")) for j in JOINTS
    ]
    out = dict(w)
    for k in ("prefix", "future"):
        a = w[k][..., swap, :].copy()
        a[..., 1] *= -1
        out[k] = a
    return out


def hip_frame(w: dict) -> dict:
    """Every frame seen from its OWN hips: pelvis at the origin, hips facing +x, z up.

    Apple's 3D body pose (Vision, in the Mac app) reports each frame this way: joints around the
    hips, turned so the hips always face the same direction, with no court position. The app's
    model is trained on exactly this view of the mocap (train, val and test alike), so it learns
    body SHAPE relative to the hips; turning of the whole body and travel are not in its input.
    """
    out = dict(w)
    for k in ("prefix", "future"):
        p = w[k] - w[k][..., J["pelvis"] : J["pelvis"] + 1, :]
        h = p[..., J["r_hip"], :] - p[..., J["l_hip"], :]
        yaw = np.arctan2(
            h[..., 0], -h[..., 1]
        )  # heading of (0, 0, 1) × hips, as canonical_transform
        c, s = np.cos(-yaw)[..., None], np.sin(-yaw)[..., None]
        out[k] = np.stack(
            [c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1], p[..., 2]], axis=-1
        ).astype(w[k].dtype)
    return out


def concat(a: dict, b: dict) -> dict:
    return {k: np.concatenate([a[k], b[k]]) if np.ndim(a[k]) else a[k] for k in a}


N_IN = 17 * 3 * 2 + 1
N_OUT = 17 * 3
TARGET_SCALE = 10.0  # displacement targets in decimetres (numbers ≈ ±1 for the network)


def targets(w: dict) -> np.ndarray:
    """(W, H, 51) future displacement from the pose at t0, in decimetres."""
    d = w["future"] - w["prefix"][:, -1:]
    return (d.reshape(d.shape[0], d.shape[1], -1) * TARGET_SCALE).astype(np.float32)


def to_positions(pred: np.ndarray, w: dict) -> np.ndarray:
    """Network output (W, H, 51) decimetres → future joint positions (W, H, 17, 3) metres."""
    return (
        w["prefix"][:, -1:].astype(np.float64)
        + pred.reshape(pred.shape[0], pred.shape[1], 17, 3) / TARGET_SCALE
    )
