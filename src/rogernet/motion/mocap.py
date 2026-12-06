# ------------------------------------------------------------
# mocap.py — Tennis-MoCap → the project's 17-joint body, in metres with z up.
#
# Source facts (README + files, checked 2026-12-01): Optitrack Flex V100 at 100 Hz, Arena-exported
# BVH with 18 joints + 5 end sites, labels.csv (player level, sex, stroke). File units are
# CENTIMETRES (thigh ≈ 35 cm, bone lengths constant to 1e-14 over time) and the vertical axis is
# BVH +Y. We convert to the court-style frame used elsewhere: x = X, y = −Z, z = Y (a proper
# rotation, so left/right are preserved), divided by 100.
# Joint mapping: rogernet.skeleton.body.TENNIS_MOCAP_BVH_TO_OURS; our "head" (top) = BVH Head
# End Site (approximate, as noted there).
# Provenance: joints are MEASURED (marker motion capture, solved to a skeleton by Arena).
# Each file = one player repeating ONE stroke type for ~10–30 s; there is no ball and no opponent.
# ------------------------------------------------------------

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rogernet.config import data_root
from rogernet.motion.bvh import forward_kinematics, parse
from rogernet.skeleton.body import JOINTS, TENNIS_MOCAP_BVH_TO_OURS, bone_lengths

STROKES = {
    0: "serve",
    1: "smash",
    2: "forehand",
    3: "forehand volley",
    4: "backhand",
    5: "backhand volley",
}
LEVELS = {0: "regular", 1: "high performance"}


@dataclass
class MocapTake:
    file: str
    player: str
    stroke: str
    level: str
    fps: float
    joints: np.ndarray  # (T, 17, 3) metres, z up, our JOINTS order
    header_frames: int = -1  # BVH header frame count (audit: may differ from the data rows)

    @property
    def duration_s(self) -> float:
        return len(self.joints) / self.fps


def mocap_dir() -> Path:
    return data_root() / "raw" / "tennis-mocap"


def to_ours(names: list[str], pos_cm: np.ndarray) -> np.ndarray:
    """(T, n_bvh, 3) cm, y up → (T, 17, 3) metres, z up, in our joint order."""
    idx = {n: i for i, n in enumerate(names)}
    src = {ours: idx[bvh] for bvh, ours in TENNIS_MOCAP_BVH_TO_OURS.items()}
    src["head"] = idx["Head_end"]
    out = pos_cm[:, [src[j] for j in JOINTS]] / 100.0
    return np.stack([out[..., 0], -out[..., 2], out[..., 1]], axis=-1)


def load_labels(d: Path) -> dict[str, dict]:
    rows = {}
    with open(d / "labels.csv", newline="") as fh:
        rd = csv.reader(fh, delimiter=";")
        next(rd)
        for r in rd:
            if len(r) >= 5 and r[0].strip():
                rows[r[0].strip()] = {
                    "level": LEVELS.get(int(r[1]), r[1]),
                    "stroke": STROKES[int(r[4])],
                }
    return rows


def load_all(d: Path | None = None) -> list[MocapTake]:
    d = d or mocap_dir()
    labels = load_labels(d)
    takes = []
    for f in sorted((d / "data").glob("*.bvh")):
        lab = labels.get(f.name)
        if lab is None:
            continue  # unlabelled file: skipped and reported by audit()
        b = parse(f)
        takes.append(
            MocapTake(
                f.name,
                f.name.split("_")[0],
                lab["stroke"],
                lab["level"],
                1.0 / b.frame_time,
                to_ours(b.names, forward_kinematics(b)),
                b.header_frames,
            )
        )
    return takes


def audit(takes: list[MocapTake], d: Path | None = None) -> dict:
    """What is in the data, and is anything physically suspicious? (Reported, never repaired.)"""
    d = d or mocap_dir()
    all_files = sorted(p.name for p in (d / "data").glob("*.bvh"))
    used = {t.file for t in takes}
    per_take = []
    for t in takes:
        v = np.linalg.norm(np.diff(t.joints, axis=0), axis=-1) * t.fps  # (T-1, 17) m/s
        bl = bone_lengths(t.joints)
        frozen = int((np.abs(np.diff(t.joints, axis=0)).max(axis=(1, 2)) == 0).sum())
        per_take.append(
            {
                "file": t.file,
                "player": t.player,
                "stroke": t.stroke,
                "frames": len(t.joints),
                "header_frames": t.header_frames,
                "seconds": round(t.duration_s, 2),
                "max_joint_speed_m_s": round(float(v.max()), 2),
                "frames_any_joint_over_25_m_s": int((v > 25).any(1).sum()),
                "frozen_frames": frozen,
                "bone_length_max_std_mm": round(float(bl.std(0).max() * 1000), 4),
                "standing_height_proxy_m": round(
                    float(
                        np.median(
                            t.joints[:, JOINTS.index("head"), 2] - t.joints[:, [3, 6], 2].min(1)
                        )
                    ),
                    3,
                ),
            }
        )
    players = sorted({t.player for t in takes})
    return {
        "files_found": len(all_files),
        "files_used": len(takes),
        "files_skipped_no_label": sorted(set(all_files) - used),
        "players": players,
        "n_players": len(players),
        "fps": sorted({t.fps for t in takes}),
        "minutes": round(sum(t.duration_s for t in takes) / 60, 2),
        "per_stroke_files": {s: sum(t.stroke == s for t in takes) for s in STROKES.values()},
        "per_take": per_take,
    }
