# ------------------------------------------------------------
# motion_io.py — the SAVED skeletal motion file. The renderer and the metrics read only this.
#
#   motion.npz    numbers: t (T,), ball (T,3), and per player P in {A, B}:
#                 P_joints (T,17,3), P_joint_vel (T,17,3), P_root (T,3), P_root_vel (T,3),
#                 P_pelvis_yaw (T,), P_visibility (T,17) bool, P_confidence (T,17),
#                 P_racket_butt (T,3), P_racket_head (T,3), P_racket_R (T,3,3) [columns shaft,
#                 normal, across], P_racket_quat (T,4) (w,x,y,z), P_racket_6d (T,6),
#                 P_racket_head_vel (T,3), P_racket_ang_vel (T,3), P_two_hand (T,),
#                 P_foot_planted (T,2) [right, left]
#   motion.json   schema, label (synthetic / real), units + court frame, joint names + parents,
#                 body + racket models, player styles, events, strokes, provenance of EVERY
#                 quantity, cutoff_s (None = no forecast: nothing is "predicted"), npz SHA-256.
# Velocities are central differences of the saved positions (offline description of a finished
# sequence; a causal model must compute its own input velocities from the past only).
# ------------------------------------------------------------

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from rogernet.rally.schema import COURT_FRAME, _clean
from rogernet.skeleton.body import BONE_NAMES, JOINTS, PARENTS
from rogernet.skeleton.racket import angular_velocity, quat_from_matrix

SCHEMA = "rogernet.skeletal_motion/v1"
PROVENANCE = ("measured", "observed", "detected", "reconstructed", "predicted", "simulated", "procedural",
              "unavailable")


def build_arrays(anim: dict) -> dict[str, np.ndarray]:
    """animate() output → flat dict of arrays for motion.npz."""
    t = anim["t"]
    out = {"t": t, "ball": anim["ball"]}
    for k, p in anim["players"].items():
        T = len(t)
        R = p["racket_R"]
        out[f"{k}_joints"] = p["joints"]
        out[f"{k}_joint_vel"] = np.gradient(p["joints"], t, axis=0)
        out[f"{k}_root"] = p["root"]
        out[f"{k}_root_vel"] = np.gradient(p["root"], t, axis=0)
        out[f"{k}_pelvis_yaw"] = p["pelvis_yaw"]
        out[f"{k}_visibility"] = np.ones((T, len(JOINTS)), bool)
        out[f"{k}_confidence"] = np.ones((T, len(JOINTS)))
        out[f"{k}_racket_butt"] = p["racket_butt"]
        out[f"{k}_racket_head"] = p["racket_head"]
        out[f"{k}_racket_R"] = R
        out[f"{k}_racket_quat"] = quat_from_matrix(R)
        out[f"{k}_racket_6d"] = np.concatenate([R[:, :, 0], R[:, :, 1]], axis=1)
        out[f"{k}_racket_head_vel"] = np.gradient(p["racket_head"], t, axis=0)
        out[f"{k}_racket_ang_vel"] = angular_velocity(R, t)
        out[f"{k}_two_hand"] = p["two_hand_weight"]
        out[f"{k}_foot_planted"] = p["foot_planted"]
    return out


def save(out_dir: Path, arrays: dict[str, np.ndarray], meta: dict) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz = out_dir / "motion.npz"
    tmp = out_dir / "motion.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    tmp.replace(npz)
    meta = {**meta, "schema": SCHEMA, "coordinate_frame": COURT_FRAME, "joints": list(JOINTS),
            "parents": list(PARENTS), "bones": list(BONE_NAMES),
            "npz_sha256": hashlib.sha256(npz.read_bytes()).hexdigest()}
    errs = validate(meta, arrays)
    if errs:
        raise ValueError("invalid motion: " + "; ".join(errs))
    js = out_dir / "motion.json"
    js.write_text(json.dumps(_clean(meta), indent=1, sort_keys=True) + "\n")
    return npz, js


def validate(meta: dict, arrays: dict) -> list[str]:
    errs = []
    for key in ("label", "fps", "players", "provenance", "events", "cutoff_s"):
        if key not in meta:
            errs.append(f"missing {key}")
    for q, prov in meta.get("provenance", {}).items():
        if prov.split(" ")[0] not in PROVENANCE:
            errs.append(f"provenance of {q} = '{prov}' not in {PROVENANCE}")
    T = len(arrays["t"])
    for name, a in arrays.items():
        if len(a) != T:
            errs.append(f"{name} has {len(a)} samples, t has {T}")
    if np.any(np.diff(arrays["t"]) <= 0):
        errs.append("time is not strictly increasing")
    return errs


def load(run_dir: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Read motion.json + motion.npz and check they belong together."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "motion.json").read_text())
    npz = run_dir / "motion.npz"
    if hashlib.sha256(npz.read_bytes()).hexdigest() != meta["npz_sha256"]:
        raise ValueError("motion.npz does not match motion.json (hash differs)")
    with np.load(npz) as z:
        arrays = {k: z[k] for k in z.files}
    return meta, arrays
