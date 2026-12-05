# ------------------------------------------------------------
# bvh.py — read a Biovision Hierarchy (BVH) file and compute every joint's 3D position.
#
# A BVH file has two parts:
#   HIERARCHY  a tree of joints; each has an OFFSET (bone vector from its parent, in the
#              parent's rest frame) and CHANNELS (which numbers per frame drive it)
#   MOTION     one row of numbers per frame: the root's position, then every joint's rotation
#              angles in degrees, in the order the CHANNELS lists them
# Forward kinematics ("FK"): a joint's world rotation = parent's world rotation × its own local
# rotation; its world position = parent's position + parent's world rotation × OFFSET.
# Local rotation for channels "Zrotation Xrotation Yrotation" = Rz · Rx · Ry (the listed order,
# applied as intrinsic rotations — the standard BVH convention).
# Units are whatever the file uses (checked by the caller); nothing is rescaled here.
# ------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class BVHJoint:
    name: str
    parent: int
    offset: np.ndarray
    channels: list[str] = field(default_factory=list)
    end_site: bool = False


@dataclass
class BVH:
    joints: list[BVHJoint]
    frame_time: float
    motion: np.ndarray  # (T, total channels)
    header_frames: int = -1  # the "Frames:" value (may disagree with the data; see parse)

    @property
    def names(self) -> list[str]:
        return [j.name for j in self.joints]


def parse(path: Path) -> BVH:
    tokens = Path(path).read_text().split()
    i, joints, stack = 0, [], []
    assert tokens[0] == "HIERARCHY"
    i = 1
    while tokens[i] != "MOTION":
        t = tokens[i]
        if t in ("ROOT", "JOINT"):
            joints.append(BVHJoint(tokens[i + 1], stack[-1] if stack else -1, np.zeros(3)))
            i += 2
        elif t == "End":  # "End Site"
            parent = stack[-1]
            joints.append(
                BVHJoint(joints[parent].name + "_end", parent, np.zeros(3), end_site=True)
            )
            i += 2
        elif t == "{":
            stack.append(len(joints) - 1)
            i += 1
        elif t == "}":
            stack.pop()
            i += 1
        elif t == "OFFSET":
            joints[stack[-1]].offset = np.array([float(x) for x in tokens[i + 1 : i + 4]])
            i += 4
        elif t == "CHANNELS":
            n = int(tokens[i + 1])
            joints[stack[-1]].channels = tokens[i + 2 : i + 2 + n]
            i += 2 + n
        else:
            raise ValueError(f"unexpected BVH token {t!r} in {path}")
    assert tokens[i + 1] == "Frames:" and tokens[i + 3] == "Frame" and tokens[i + 4] == "Time:"
    n_frames, frame_time = int(tokens[i + 2]), float(tokens[i + 5])
    n_ch = sum(len(j.channels) for j in joints)
    vals = np.array(tokens[i + 6 :], dtype=float)
    if vals.size % n_ch:
        raise ValueError(
            f"{path}: {vals.size} motion values is not a whole number of {n_ch}-channel frames"
        )
    # trust the data rows (whole frames) over the header count; the mismatch is kept for the audit
    return BVH(joints, frame_time, vals.reshape(-1, n_ch), n_frames)


def _rot(axis: str, deg: np.ndarray) -> np.ndarray:
    """(T,) degrees → (T, 3, 3) rotation matrices about one axis."""
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    one, zero = np.ones_like(a), np.zeros_like(a)
    if axis == "X":
        m = [[one, zero, zero], [zero, c, -s], [zero, s, c]]
    elif axis == "Y":
        m = [[c, zero, s], [zero, one, zero], [-s, zero, c]]
    else:
        m = [[c, -s, zero], [s, c, zero], [zero, zero, one]]
    return np.moveaxis(np.array(m), (0, 1), (-2, -1))


def forward_kinematics(b: BVH) -> np.ndarray:
    """(T, n_joints, 3) world positions of every joint and end site, in file units."""
    T = len(b.motion)
    pos = np.zeros((T, len(b.joints), 3))
    rot = np.zeros((T, len(b.joints), 3, 3))
    col = 0
    for k, j in enumerate(b.joints):
        local = np.broadcast_to(np.eye(3), (T, 3, 3)).copy()
        trans = np.zeros((T, 3))
        for ch in j.channels:
            v = b.motion[:, col]
            col += 1
            if ch.endswith("position"):
                trans[:, "XYZ".index(ch[0])] = v
            else:
                local = local @ _rot(ch[0], v)
        if j.parent < 0:
            rot[:, k] = local
            pos[:, k] = j.offset + trans
        else:
            rot[:, k] = rot[:, j.parent] @ local
            pos[:, k] = pos[:, j.parent] + np.einsum("tij,j->ti", rot[:, j.parent], j.offset)
    return pos
