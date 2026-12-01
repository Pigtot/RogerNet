# ------------------------------------------------------------
# body.py — the 17-joint skeleton used everywhere in rogernet.skeleton.
#
# Convention [Choice]: Human3.6M 17-joint order. Why this one:
#   * it is what common 3D pose lifters output (e.g. MotionBERT, VideoPose3D), which is the
#     likely route for broadcast footage (Milestone B); it has a PELVIS root, which COCO-17 lacks;
#   * Fine-Tennis10's card does not state its joint order (checked 2026-11-30), so we keep our own
#     convention and map datasets onto it;
#   * Tennis-MoCap's BVH (18 joints) maps onto it joint-for-joint except nose/head-top (below).
# Extra points that matter for tennis but are NOT in H36M-17 (hands, toes) are left out for now;
# the racket is attached to the WRIST (as Vid2Player3D does: "attaching the end of the racket's
# handle to the character's wrist joint").
#
# Representation of a player at one instant:
#   root position (pelvis, metres, court frame)  +  facing yaw (radians)  +  joint positions.
# Global court motion (root path) is kept separate from local articulation (joints − root).
# ------------------------------------------------------------

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

JOINTS = ("pelvis", "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle", "spine", "thorax",
          "nose", "head", "l_shoulder", "l_elbow", "l_wrist", "r_shoulder", "r_elbow", "r_wrist")
J = {n: i for i, n in enumerate(JOINTS)}
PARENTS = (-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15)
BONES = tuple((p, c) for c, p in enumerate(PARENTS) if p >= 0)       # (parent, child) pairs
BONE_NAMES = tuple(f"{JOINTS[p]}→{JOINTS[c]}" for p, c in BONES)

# Datasets → our order. None = joint not provided by that dataset (must be masked, not zero).
COCO17_TO_OURS = {                       # COCO keypoint index → our joint (2D detectors, ViTPose)
    0: "nose", 5: "l_shoulder", 6: "r_shoulder", 7: "l_elbow", 8: "r_elbow", 9: "l_wrist",
    10: "r_wrist", 11: "l_hip", 12: "r_hip", 13: "l_knee", 14: "r_knee", 15: "l_ankle", 16: "r_ankle"}
# pelvis = mid-hips, thorax = mid-shoulders can be DERIVED from COCO; spine and head-top cannot.
TENNIS_MOCAP_BVH_TO_OURS = {             # data/raw/tennis-mocap/*.bvh joint names
    "Hips": "pelvis", "RightHip": "r_hip", "RightKnee": "r_knee", "RightAnkle": "r_ankle",
    "LeftHip": "l_hip", "LeftKnee": "l_knee", "LeftAnkle": "l_ankle", "Chest": "spine",
    "Neck": "thorax", "Head": "nose", "LeftShoulder": "l_shoulder", "LeftElbow": "l_elbow",
    "LeftWrist": "l_wrist", "RightShoulder": "r_shoulder", "RightElbow": "r_elbow", "RightWrist": "r_wrist"}
# (BVH "Head" is the head base; its End Site is the closest thing to our head-top. Approximate.)


@dataclass(frozen=True)
class BodyModel:
    """Segment lengths as fractions of standing height H.

    Source: Drillis & Contini (1966) segment proportions as tabulated in Winter, *Biomechanics and
    Motor Control of Human Movement* (thigh 0.245H, shank 0.246H, ankle height 0.039H, upper arm
    0.186H, forearm 0.146H, shoulder width 0.259H). Hip-joint spacing and the spine split are
    [Choice] round numbers. These describe an average adult, not any particular player.
    """
    height_m: float = 1.85
    thigh: float = 0.245
    shank: float = 0.246
    ankle_h: float = 0.039
    hip_half_w: float = 0.05
    spine: float = 0.125            # pelvis → spine (mid-torso)
    upper_torso: float = 0.15       # spine → thorax (between the shoulders)
    shoulder_half_w: float = 0.115
    neck: float = 0.11              # thorax → nose
    head: float = 0.09              # nose → head top
    upper_arm: float = 0.186
    forearm: float = 0.146

    def m(self, name: str) -> float:
        """A segment length in metres."""
        return getattr(self, name) * self.height_m

    @property
    def leg_len(self) -> float:
        return self.m("thigh") + self.m("shank")

    @property
    def arm_len(self) -> float:
        return self.m("upper_arm") + self.m("forearm")

    @property
    def pelvis_stand_z(self) -> float:
        """Pelvis height when standing with straight legs."""
        return self.m("ankle_h") + self.leg_len

    def as_dict(self) -> dict:
        return asdict(self)


def rest_bone_lengths(bm: BodyModel) -> np.ndarray:
    """Target length of every bone in BONES order (metres)."""
    sh = np.hypot(bm.m("shoulder_half_w"), 0.0)
    L = {"r_hip": bm.m("hip_half_w"), "l_hip": bm.m("hip_half_w"), "r_knee": bm.m("thigh"),
         "l_knee": bm.m("thigh"), "r_ankle": bm.m("shank"), "l_ankle": bm.m("shank"),
         "spine": bm.m("spine"), "thorax": bm.m("upper_torso"), "nose": bm.m("neck"), "head": bm.m("head"),
         "l_shoulder": sh, "r_shoulder": sh, "l_elbow": bm.m("upper_arm"), "r_elbow": bm.m("upper_arm"),
         "l_wrist": bm.m("forearm"), "r_wrist": bm.m("forearm")}
    return np.array([L[JOINTS[c]] for _, c in BONES])


def bone_lengths(joints: np.ndarray) -> np.ndarray:
    """(..., 17, 3) joint positions → (..., 16) bone lengths in BONES order."""
    p = np.array([b[0] for b in BONES])
    c = np.array([b[1] for b in BONES])
    return np.linalg.norm(joints[..., c, :] - joints[..., p, :], axis=-1)


# ---------------------------------------------------------------- geometry helpers


def unit(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), eps)


def yaw_frame(yaw: float) -> np.ndarray:
    """Body axes in the court frame: columns = forward, left, up (yaw about z)."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def two_bone_ik(root: np.ndarray, target: np.ndarray, l1: float, l2: float, pole: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray, float]:
    """Place a 2-segment limb (shoulder→elbow→wrist or hip→knee→ankle).

    Bone lengths are kept EXACTLY. If the target is out of reach, the limb straightens toward it
    and the end point falls short. Returns (middle joint, end joint, shortfall in metres).
    `pole` is the direction the middle joint (elbow/knee) should bend toward.
    """
    d_vec = target - root
    d_raw = float(np.linalg.norm(d_vec))
    u = unit(d_vec) if d_raw > 1e-9 else unit(pole)
    d = float(np.clip(d_raw, abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4))
    cos_a = np.clip((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1.0, 1.0)
    w = pole - np.dot(pole, u) * u
    if np.linalg.norm(w) < 1e-6:                      # pole parallel to the limb: pick any normal
        w = np.cross(u, [0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.cross(u, [1.0, 0.0, 0.0])
    w = unit(w)
    mid = root + l1 * (cos_a * u + np.sqrt(1 - cos_a * cos_a) * w)
    end = root + d * u
    return mid, end, max(0.0, d_raw - d)
