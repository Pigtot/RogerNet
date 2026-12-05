# ------------------------------------------------------------
# evaluate.py — how far are forecast joints from the measured joints? (millimetres)
#
#   MPJPE ("mean per-joint position error")  average distance over the 17 joints at one future
#            time. Reported two ways, because they answer different questions:
#     body shape  root-relative: each pose minus its own pelvis (how well the SWING is predicted)
#     on the floor  global: positions in the body-centred frame of t0 (swing + where the body moves)
#   root path  error of the pelvis alone (where the player goes)
#   per joint  which body parts are hardest (the racket wrist usually)
#   bone check  how much predicted bone lengths differ from that player's measured bone lengths
#               (a plausibility check: real bones do not stretch; the networks are not told this)
# Uncertainty: cluster bootstrap over TAKES (one player × one stroke); windows from one take are
# not independent. All test players come from the held-out fold, so every number is "new people".
# ------------------------------------------------------------

from __future__ import annotations

import numpy as np

from rogernet.evaluation.metrics import cluster_bootstrap_mean
from rogernet.skeleton.body import JOINTS, bone_lengths


def joint_errors(pred_pos: np.ndarray, true_pos: np.ndarray) -> dict[str, np.ndarray]:
    """pred/true (W, H, 17, 3) metres → errors in millimetres."""
    rel_p = pred_pos - pred_pos[:, :, :1]
    rel_t = true_pos - true_pos[:, :, :1]
    return {
        "body shape (root-relative)": np.linalg.norm(rel_p - rel_t, axis=-1) * 1000,  # (W, H, 17)
        "on the floor (global)": np.linalg.norm(pred_pos - true_pos, axis=-1) * 1000,
        "root path (pelvis)": np.linalg.norm(pred_pos[:, :, 0] - true_pos[:, :, 0], axis=-1) * 1000,
    }


def bone_error_mm(pred_pos: np.ndarray, prefix_last: np.ndarray) -> np.ndarray:
    """(W, H) mean |predicted bone length − the player's bone length at t0| in mm."""
    ref = bone_lengths(prefix_last)[:, None]  # (W, 1, 16) measured at t0 (causal)
    return np.abs(bone_lengths(pred_pos) - ref).mean(-1) * 1000


def summarize(
    name: str, pred_pos: np.ndarray, w: dict, fps: float, horizons_s, n_boot=500, seed=0
) -> tuple[list, dict]:
    err = joint_errors(pred_pos, w["future"].astype(np.float64))
    bone = bone_error_mm(pred_pos, w["prefix"][:, -1].astype(np.float64))
    clusters = w["take"]
    rows, js = [], {}
    for hs in horizons_s:
        h = round(hs * fps) - 1
        for kind, e in err.items():
            v = e[:, h].mean(-1) if e.ndim == 3 else e[:, h]
            m, lo, hi = cluster_bootstrap_mean(v, clusters, n_boot, seed)
            rows.append(
                [
                    name,
                    kind,
                    hs,
                    "all",
                    f"{m:.1f}",
                    f"{lo:.1f}",
                    f"{hi:.1f}",
                    len(v),
                    len(np.unique(clusters)),
                ]
            )
            js.setdefault(kind, {})[f"@{hs}"] = [m, lo, hi]
        js.setdefault("bone_length_error_mm", {})[f"@{hs}"] = float(bone[:, h].mean())
        rel = err["body shape (root-relative)"][:, h]
        js.setdefault("per_joint_mm", {})[f"@{hs}"] = {
            j: float(rel[:, i].mean()) for i, j in enumerate(JOINTS)
        }
        for s in np.unique(w["stroke"]):
            msk = w["stroke"] == s
            js.setdefault("per_stroke_mm", {}).setdefault(str(s), {})[f"@{hs}"] = float(
                rel[msk].mean()
            )
        for p in np.unique(w["player"]):
            msk = w["player"] == p
            js.setdefault("per_player_mm", {}).setdefault(str(p), {})[f"@{hs}"] = float(
                rel[msk].mean()
            )
    return rows, js


def curve(name: str, pred_pos: np.ndarray, w: dict, fps: float) -> list:
    err = joint_errors(pred_pos, w["future"].astype(np.float64))
    rows = []
    for h in range(pred_pos.shape[1]):
        rows.append(
            [name, f"{(h + 1) / fps:.2f}"]
            + [f"{(e[:, h].mean(-1) if e.ndim == 3 else e[:, h]).mean():.2f}" for e in err.values()]
        )
    return rows
