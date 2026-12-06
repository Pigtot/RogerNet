# Check whether the two pixel detectors find complementary targets before combining their scores.
import argparse
import csv
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from train_ball_heatmap import WORK, H, W
from train_ball_ranker import matches

from rogernet.models.ball_heatmap import mlx_heatmap


def candidates(field, n=12):
    # Suppress neighboring cells around each returned center to count a ball only once.
    result = []
    for _ in range(n):
        y, x = np.unravel_index(field.argmax(), field.shape)
        result.append((2 * x / W, 2 * y / H, float(field[y, x])))
        field[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4] = -np.inf
    return np.array(result)


def combined(rows, cnn):
    tree = np.array(rows)
    # A 12-pixel neighborhood at 1080p allows the detectors to disagree over the
    # precise center of a blurred ball, but not to endorse a distant proposal.
    distance = np.linalg.norm((tree[:, None, :2] - cnn[None, :, :2]) * [1920, 1080], axis=-1)
    logits = np.where(distance <= 12, cnn[None, :, 2], -5.0).max(axis=1)
    tree_logits = np.where(distance <= 12, tree[:, None, 2], -5.0).max(axis=0)
    return (
        np.vstack([tree[:, :2], cnn[:, :2]]),
        np.r_[tree[:, 2], tree_logits],
        np.r_[logits, cnn[:, 2]],
    )


def batches(folder, cnn_folder, split):
    tree = {}
    with (folder / f"predictions-{split}.csv").open() as f:
        for r in csv.DictReader(f):
            tree.setdefault((r["clip"], int(r["frame"])), []).append(
                [float(r[c]) for c in ["x", "y", "logit"]]
            )
    poses = {name: refs for name, _, refs in matches(split)}
    model = mlx_heatmap()
    model.load_weights(str(cnn_folder / "best.safetensors"))
    for f in sorted((WORK / split).glob("*.npz")):
        with np.load(f) as data:
            frames, indices = data["image"], data["frame"]
        for start in range(0, len(indices), 8):
            fields = np.array(
                model(mx.array(frames[start : start + 8]).astype(mx.float32) / 127.5 - 1)
            )
            for i, field in enumerate(fields):
                index = int(indices[start + i])
                reference = poses[f.stem][index]
                if reference[0] is None:
                    continue
                c = candidates(field)
                t = tree.get((f.stem, index))
                if t:
                    xy, tr, ht = combined(t, c)
                else:
                    xy, tr, ht = c[:, :2], np.full(len(c), -5.0), c[:, 2]
                errors = np.linalg.norm((xy - reference) * [1920, 1080], axis=1)
                yield errors, tr, ht


def run(folder, cnn_folder):
    ratios = [0, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, None]
    report = {}
    for split in ["val", "development"]:
        dist = {str(r): [] for r in ratios}
        for errors, tree, cnn in batches(folder, cnn_folder, split):
            for r in ratios:
                score = cnn if r is None else tree + r * cnn
                # For equal logits prefer the originating detector's location.
                if r is None:
                    pick = np.flatnonzero(score == score.max())[-1]
                else:
                    pick = score.argmax()
                dist[str(r)].append(errors[pick])
        report[split] = {
            r: {
                "hits15": int(np.sum(np.array(d) <= 15)),
                "hits22": int(np.sum(np.array(d) <= np.hypot(1920, 1080) * 0.01)),
                "visible": len(d),
            }
            for r, d in dist.items()
        }
        print(split, report[split], flush=True)
    best = max(ratios, key=lambda r: report["val"][str(r)]["hits15"])
    report["chosen_on_validation"] = best
    (cnn_folder / "appearance-fusion.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("appearance", type=Path)
    p.add_argument("heatmap", type=Path)
    a = p.parse_args()
    run(a.appearance, a.heatmap)
