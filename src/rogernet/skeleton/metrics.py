# ------------------------------------------------------------
# metrics.py — physical-plausibility checks for a saved skeletal motion (any source).
#
# These are KINEMATIC CHECKS (is the motion physically possible / consistent?), not accuracy
# scores: a procedural animation can pass all of them and still be nothing like a real player.
#   bone lengths        each bone's deviation from its own median length (mm)
#   foot sliding        horizontal ankle speed while the foot is on the ground (cm/s)
#   racket attachment   distance butt ↔ racket-hand wrist (m), and 2nd hand ↔ handle (two-handers)
#   contact consistency racket-head centre and string plane vs ball centre at each racket contact
#   teleport check      largest joint / root / racket speeds (m/s) against human limits
#   jitter              mean |third time-derivative| of joint positions (m/s³)
#   ball physics        free-flight residual |a − (g − k|v|v)| between events (m/s²); samples
#                       within one frame of a bounce/contact are EXCLUDED (velocity jumps there)
# ------------------------------------------------------------

from __future__ import annotations

import numpy as np

from rogernet.physics import BallParams
from rogernet.skeleton.body import J, bone_lengths

HUMAN_LIMIT = {"root_speed_m_s": 12.0, "joint_speed_m_s": 25.0, "racket_head_speed_m_s": 60.0}


def ball_flight_residual(t: np.ndarray, ball: np.ndarray, events: list[dict], params: BallParams = BallParams()
                         ) -> tuple[np.ndarray, np.ndarray]:
    """(T,) residual magnitude (NaN near impacts / edges) and (T,) bool 'free flight' mask."""
    v = np.gradient(ball, t, axis=0)
    a = np.gradient(v, t, axis=0)
    k, g = params.k_per_m, params.gravity_m_s2
    pred = np.array([0.0, 0.0, -g]) - k * np.linalg.norm(v, axis=1, keepdims=True) * v
    res = np.linalg.norm(a - pred, axis=1)
    dt = float(np.median(np.diff(t)))
    free = np.ones(len(t), bool)
    free[:2] = free[-2:] = False
    for e in events:
        if e["type"] in ("bounce", "contact", "net", "point_end"):
            free[np.abs(t - e["t"]) <= 2.5 * dt] = False
    # after a net stop or the point end the ball is not in free flight any more
    ends = [e["t"] for e in events if e["type"] in ("net",)]
    if ends:
        free[t >= min(ends)] = False
    res[~free] = np.nan
    return res, free


def compute(meta: dict, A: dict) -> dict:
    t = A["t"]
    dt = float(np.median(np.diff(t)))
    rm = meta["racket_model"]
    out = {"n_frames": int(len(t)), "duration_s": float(t[-1] - t[0]), "fps": meta["fps"], "players": {}}
    for k, info in meta["players"].items():
        jts = A[f"{k}_joints"]
        bl = bone_lengths(jts)
        dev = np.abs(bl - np.median(bl, axis=0))
        ank = jts[:, [J["r_ankle"], J["l_ankle"]]]
        ground = ank[:, :, 2] <= ank[:, :, 2].min() + 0.02          # ankle within 2 cm of its lowest
        hv = np.linalg.norm(np.diff(ank[:, :, :2], axis=0), axis=-1) / dt
        on = ground[1:] & ground[:-1]
        dom = "r" if info["style"]["handedness"] == "right" else "l"
        free = "l" if dom == "r" else "r"
        attach = np.linalg.norm(A[f"{k}_racket_butt"] - jts[:, J[f"{dom}_wrist"]], axis=1)
        R = A[f"{k}_racket_R"]
        two = A[f"{k}_two_hand"] > 0.99
        grip2 = np.linalg.norm(jts[:, J[f"{free}_wrist"]] - (A[f"{k}_racket_butt"] + rm["grip2_m"] * R[:, :, 0]), axis=1)
        jv = np.linalg.norm(A[f"{k}_joint_vel"], axis=-1)
        jerk = np.gradient(np.gradient(A[f"{k}_joint_vel"], t, axis=0), t, axis=0)
        contacts = []
        for e in meta["events"]:
            if e["type"] != "contact" or e.get("player") != k:
                continue
            i = int(np.argmin(np.abs(t - e["t"])))
            b = A["ball"][i]
            h = A[f"{k}_racket_head"][i]
            n = R[i, :, 1]
            off = b - h
            contacts.append({"t": e["t"], "head_to_ball_m": float(np.linalg.norm(off)),
                             "ball_to_string_plane_m": float(abs(off @ n)),
                             "in_plane_offset_m": float(np.linalg.norm(off - (off @ n) * n)),
                             "inside_head": bool(np.hypot((off @ R[i, :, 0]) / rm["head_half_len_m"],
                                                          (off @ R[i, :, 2]) / rm["head_half_wid_m"]) <= 1.0)})
        out["players"][k] = {
            "bone_dev_max_mm": float(dev.max() * 1000), "bone_dev_mean_mm": float(dev.mean() * 1000),
            "bone_dev_per_bone_max_mm": (dev.max(0) * 1000).round(4).tolist(),
            "foot_on_ground_fraction": float(ground.mean()),
            "foot_slide_mean_cm_s": float(hv[on].mean() * 100) if on.any() else None,
            "foot_slide_p95_cm_s": float(np.percentile(hv[on], 95) * 100) if on.any() else None,
            "racket_attach_max_m": float(attach.max()),
            "grip2_error_mean_m": float(grip2[two].mean()) if two.any() else None,
            "grip2_error_max_m": float(grip2[two].max()) if two.any() else None,
            "two_hand_frames": int(two.sum()),
            "max_root_speed_m_s": float(np.linalg.norm(A[f"{k}_root_vel"][:, :2], axis=1).max()),
            "max_joint_speed_m_s": float(jv.max()),
            "max_racket_head_speed_m_s": float(np.linalg.norm(A[f"{k}_racket_head_vel"], axis=1).max()),
            "jitter_mean_m_s3": float(np.linalg.norm(jerk, axis=-1).mean()),
            "contacts": contacts,
        }
        p = out["players"][k]
        p["teleport_flags"] = [name for name, lim in HUMAN_LIMIT.items()
                               if p["max_" + name.replace("_m_s", "") + "_m_s"] > lim]
    res, free = ball_flight_residual(t, A["ball"], meta["events"])
    out["ball_free_flight_residual"] = {
        "rms_m_s2": float(np.sqrt(np.nanmean(res ** 2))), "max_m_s2": float(np.nanmax(res)),
        "n_free_flight_frames": int(free.sum()),
        "note": "finite-difference acceleration of the SAVED ball vs gravity + drag; impacts excluded"}
    return out
