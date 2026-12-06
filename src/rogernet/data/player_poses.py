# Build causal 5-Hz image-space joint windows and separately match later visible Vision observations for scoring.
import bisect
import hashlib
import json
from pathlib import Path

import numpy as np

from rogernet.models.player_pose import HORIZONS, JOINTS, STEPS


def plan(root: Path, *, test_offset: int = 0) -> dict:
    groups = {}
    for split, count in (("train", 48), ("val", 12), ("test", 18)):
        names = {
            "_".join(pair) for pair in json.loads((root / "info" / f"{split}.json").read_text())
        }
        names = [n for n in names if (root / "videos" / f"{n}.mp4").is_file()]
        offset = test_offset if split == "test" else 0
        groups[split] = sorted(
            names, key=lambda n: hashlib.sha256(("rogernet-pose-0:" + n).encode()).digest()
        )[offset : offset + count]
    for one, two in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not {n.split("_")[0] for n in groups[one]} & {n.split("_")[0] for n in groups[two]}
    return groups


def joint_map(row: dict, side: str) -> dict:
    record = row.get(side + "Pose")
    if not record:
        return {}
    pairs = record["joints"]
    return pairs if isinstance(pairs, dict) else dict(zip(pairs[::2], pairs[1::2], strict=True))


def shape(row, side):
    foot = row.get(side)
    joints = joint_map(row, side)
    if foot is None or not joints:
        return None
    xy = np.array(
        [
            [p["x"] - foot["x"], p["y"] - foot["y"]] if (p := joints.get(j)) else [0, 0]
            for j in JOINTS
        ]
    )
    mask = np.array([j in joints for j in JOINTS])
    # Neck-to-ankle height agrees between the native rectangles and any movie resolution.
    scale = -xy[1, 1] if mask[1] else -xy[2, 1] * 1.85
    if not 0.012 <= scale <= 0.7:
        return None
    return xy, mask, scale


def windows(record, side):
    rows, cuts = record["observations"], record["cuts"]
    stamps = [r["t"] for r in rows]
    shapes = [shape(r, side) for r in rows]
    for i, (cutoff, current) in enumerate(zip(stamps, shapes, strict=True)):
        if current is None:
            continue
        cut_idx = bisect.bisect_right(cuts, cutoff)
        start = cuts[cut_idx - 1] if cut_idx else -np.inf
        stop = cuts[cut_idx] if cut_idx < len(cuts) else np.inf
        x = np.zeros((len(JOINTS), STEPS, 3), dtype=np.float32)
        used = []
        for k in range(STEPS):
            t = cutoff - (STEPS - 1 - k) * 0.2
            b = bisect.bisect_left(stamps, t, 0, i + 1)
            near = min((j for j in (b - 1, b) if 0 <= j <= i), key=lambda j: abs(stamps[j] - t))
            if stamps[near] < start or abs(stamps[near] - t) > 0.115 or shapes[near] is None:
                continue
            xy, mask, _ = shapes[near]
            x[:, k, :2] = xy / current[2]
            x[:, k, 2] = mask
            used.append(stamps[near])
        if len(used) < 3 or max(np.diff(used)) > 0.45:
            continue
        y = np.zeros((len(HORIZONS), len(JOINTS), 2), dtype=np.float32)
        visible = np.zeros(y.shape[:-1], dtype=bool)
        for h, ahead in enumerate(HORIZONS):
            t = cutoff + ahead
            b = bisect.bisect_left(stamps, t)
            j = min(
                (j for j in (b - 1, b) if 0 <= j < len(stamps)), key=lambda j: abs(stamps[j] - t)
            )
            if t >= stop or stamps[j] >= stop or abs(stamps[j] - t) > 0.115 or shapes[j] is None:
                continue
            future, future_mask, _ = shapes[j]
            y[h] = future / current[2]
            visible[h] = future_mask & current[1]
        yield x.reshape(len(JOINTS), -1), y, visible, current[2], cutoff
