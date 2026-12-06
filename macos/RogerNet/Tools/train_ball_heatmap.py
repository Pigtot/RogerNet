# Train and score a causal full-image ball detector on original match video and sparse visible labels.
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from train_ball_ranker import DEV, matches

from rogernet.config import project_root
from rogernet.video.probe import frame_times

ROOT = project_root()
WORK = ROOT / "outputs/ball-heatmap"
W, H, PATCH = 640, 360, 48
PROPOSAL_WIDTH = 67  # Frozen v2 binary layout: frame, PTS, xy and 63 image features.


def read_examples(movie, refs):
    stamps = frame_times(movie)
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-threads",
        "2",
        "-i",
        str(movie),
        "-map",
        "0:v:0",
        "-filter_threads",
        "1",
        "-vf",
        f"scale={W}:{H}:flags=area",
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "yuv444p",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    past = deque()
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        for index, stamp in enumerate(stamps):
            raw = proc.stdout.read(W * H * 3)
            if len(raw) != W * H * 3:
                raise ValueError(f"Incomplete frame {index} of {movie}")
            planes = np.frombuffer(raw, dtype=np.uint8).reshape(3, H, W)
            if index in refs:
                lum = planes[0].astype(np.int16)
                earlier_frames = (past[-1][1], past[0][1]) if past else (lum, lum)
                motion = [np.clip(lum - earlier + 128, 0, 255) for earlier in earlier_frames]
                yield index, np.stack([*planes, *motion], axis=-1).astype(np.uint8)
            past.append((stamp, planes[0].copy()))
            while len(past) > 1 and past[1][0] <= stamp - 0.10:
                past.popleft()
        if proc.wait():
            raise ValueError(f"Cannot decode {movie}")


def extract(entry, split):
    name, movie, refs = entry
    folder = WORK / split
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / (name + ".npz")
    if dest.is_file():
        return
    images, targets, indices = [], [], []
    candidates = ROOT / f"outputs/ball-ranker-v2/data/{split}/{name}.bin"
    proposals = (
        np.fromfile(candidates, dtype=np.float32).reshape(-1, PROPOSAL_WIDTH)
        if candidates.exists()
        else None
    )
    rng = np.random.default_rng(int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
    for index, frame in read_examples(movie, refs):
        xy = refs[index]
        target = (
            np.array(xy, dtype=np.float32) * [W, H]
            if xy[0] is not None
            else np.array([-1000, -1000])
        )
        if split != "train":
            images.append(frame)
            targets.append(target)
            indices.append(index)
            continue
        if xy[0] is None:
            continue
        centers = list(target + rng.integers(-10, 11, (2, 2)))
        if proposals is not None:
            start, end = np.searchsorted(proposals[:, 0], [index, index + 1])
            options = proposals[start:end, 2:4] * [W, H]
            options = options[np.linalg.norm(options - target, axis=1) > PATCH]
            if len(options):
                centers.extend([options[0], options[rng.integers(min(35, len(options)))]])
        centers.append(rng.uniform([0, 0], [W, H]))
        for center in centers:
            left, top = np.clip(
                np.rint(center).astype(int) - PATCH // 2, [0, 0], [W - PATCH, H - PATCH]
            )
            images.append(frame[top : top + PATCH, left : left + PATCH].copy())
            targets.append(target - [left, top])
            indices.append(index)
    partial = dest.with_suffix(".partial.npz")
    np.savez(
        partial,
        image=np.array(images, np.uint8),
        target=np.array(targets, np.float32),
        frame=np.array(indices, np.int32),
    )
    partial.replace(dest)


def extract_split(split, workers):
    entries = list(matches(split))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, _ in enumerate(pool.map(lambda entry: extract(entry, split), entries), 1):
            if n % 40 == 0 or n == len(entries):
                print(split, n, "/", len(entries), flush=True)


def load_patches(hard=False):
    xs, ys = [], []
    for f in sorted((WORK / "train").glob("*.npz")):
        with np.load(f) as a:
            if len(a["target"]):
                xs.append(a["image"])
                ys.append(a["target"])
    if hard:
        for f in sorted((WORK / "hard").glob("*.npz")):
            with np.load(f) as a:
                if len(a["image"]):
                    xs.append(a["image"])
                    ys.append(np.full((len(a["image"]), 2), -1000, dtype=np.float32))
    return np.concatenate(xs), np.concatenate(ys)


def mine(model):
    import mlx.core as mx

    folder = WORK / "hard"
    folder.mkdir(exist_ok=True)
    for name, movie, refs in matches("train"):
        destination = folder / (name + ".npz")
        if destination.exists():
            continue
        visible = [(i, xy) for i, xy in sorted(refs.items()) if xy[0] is not None]
        sample = dict(visible[::3])
        patches = []
        for index, frame in read_examples(movie, sample):
            field = np.array(model(mx.array(frame[None]).astype(mx.float32) / 127.5 - 1)[0])
            # Retain the two most convincing false peaks well outside the annotated ball.
            x, y = np.rint(np.array(sample[index]) * [W / 2, H / 2]).astype(int)
            field[max(0, y - 16) : y + 17, max(0, x - 16) : x + 17] = -np.inf
            for _ in range(2):
                iy, ix = np.unravel_index(field.argmax(), field.shape)
                if not np.isfinite(field[iy, ix]):
                    break
                field[max(0, iy - 14) : iy + 15, max(0, ix - 14) : ix + 15] = -np.inf
                left = min(W - PATCH, max(0, ix * 2 - PATCH // 2))
                top = min(H - PATCH, max(0, iy * 2 - PATCH // 2))
                patches.append(frame[top : top + PATCH, left : left + PATCH].copy())
        np.savez(destination, image=np.array(patches, np.uint8))


def augment(images, targets, rng):
    # Court-level footage often washes a yellow ball out to white. Vary color and
    # exposure together across time, keeping each motion channel on the same gain.
    images = images.astype(np.float32) / 127.5 - 1
    n = len(images)
    gain = rng.uniform(0.65, 1.4, (n, 1, 1)).astype(np.float32)
    offset = rng.uniform(-0.18, 0.18, (n, 1, 1)).astype(np.float32)
    images[..., 0] = images[..., 0] * gain + offset
    images[..., 3:] *= gain[..., None]
    saturation = rng.uniform(0, 1.5, (n, 1, 1, 1)).astype(np.float32)
    saturation[rng.random(n) < 0.30] = 0
    images[..., 1:3] = images[..., 1:3] * saturation + rng.uniform(
        -0.08, 0.08, (n, 1, 1, 2)
    ).astype(np.float32)
    flip = rng.random(n) < 0.5
    images[flip] = images[flip, :, ::-1, :]
    targets[flip, 0] = images.shape[2] - 1 - targets[flip, 0]
    return np.clip(images, -1, 1), targets


def evaluate(model, split, sample_every=1, save=None):
    import mlx.core as mx

    outputs = []
    for f in sorted((WORK / split).glob("*.npz")):
        with np.load(f) as a:
            targets = a["target"][::sample_every]
            if not len(targets):
                continue
            images = a["image"][::sample_every]
            frames = a["frame"][::sample_every]
            for i in range(0, len(targets), 10):
                heat = model(mx.array(images[i : i + 10]).astype(mx.float32) / 127.5 - 1)
                shape = heat.shape
                field = heat.reshape(shape[0], -1)
                argmax = np.asarray(mx.argmax(field, axis=1))
                logits = np.asarray(mx.max(field, axis=1))
                for j, (place, logit) in enumerate(zip(argmax, logits)):
                    y, x = np.unravel_index(place, shape[1:])
                    target = targets[i + j]
                    dist = (
                        float(3 * np.linalg.norm(target - [x * 2, y * 2]))
                        if target[0] >= 0
                        else None
                    )
                    outputs.append(
                        {
                            "clip": f.stem,
                            "frame": int(frames[i + j]),
                            "score": float(logit),
                            "error": dist,
                            "x": float(x * 2 / W),
                            "y": float(y * 2 / H),
                        }
                    )
    valid = [r["error"] for r in outputs if r["error"] is not None]
    if not valid:
        raise ValueError(f"No visible targets for {split}")
    result = {
        "visible": len(valid),
        "hits15": int(np.sum(np.array(valid) <= 15)),
        "hits22": int(np.sum(np.array(valid) <= np.hypot(1920, 1080) / 100)),
        "median_px": float(np.median(valid)),
    }
    if save:
        (save / f"{split}-predictions.json").write_text(json.dumps(outputs))
    return result


def camera_patches(model, names, rng):
    import mlx.core as mx

    patches, labels = [], []
    for name in names:
        with np.load(WORK / "development" / (name + ".npz")) as data:
            frames, targets = data["image"], data["target"]
        for frame, target in zip(frames, targets):
            if target[0] < 0:
                continue
            field = np.array(model(mx.array(frame[None]).astype(mx.float32) / 127.5 - 1)[0])
            x, y = np.rint(target / 2).astype(int)
            field[max(0, y - 18) : y + 19, max(0, x - 18) : x + 19] = -np.inf
            centers = list(target + rng.integers(-14, 15, (10, 2)))
            for _ in range(8):
                iy, ix = np.unravel_index(field.argmax(), field.shape)
                field[max(0, iy - 12) : iy + 13, max(0, ix - 12) : ix + 13] = -np.inf
                centers.append(np.array([2 * ix, 2 * iy]))
            for center in centers:
                left, top = np.clip(
                    np.rint(center).astype(int) - PATCH // 2, [0, 0], [W - PATCH, H - PATCH]
                )
                patches.append(frame[top : top + PATCH, left : left + PATCH].copy())
                labels.append(target - [left, top])
    return np.array(patches), np.array(labels, dtype=np.float32)


def train(epochs, hard=False, adapt=None):
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx import nn

    from rogernet.models.ball_heatmap import mlx_heatmap

    mx.random.seed(17)
    rng = np.random.default_rng(17)
    model = mlx_heatmap()
    run = WORK / "contrast-motion" if hard else WORK
    if adapt:
        run = WORK / ("adapt-" + adapt)
    run.mkdir(exist_ok=True)
    if adapt:
        model.load_weights(str(WORK / "contrast-motion/best.safetensors"))
    elif hard:
        model.load_weights(str(WORK / "best.safetensors"))
        mine(model)
    optimizer = optim.AdamW(learning_rate=0.00016 if adapt else 0.00055 if hard else 0.001)
    xs, ys = load_patches(hard)
    if adapt:
        # Rehearse original broadcast examples and use only the declared development match(es).
        # Checkpoint selection below always uses the same RacketVision validation frames.
        local_x, local_y = camera_patches(model, DEV if adapt == "both" else [adapt], rng)
        original = rng.choice(len(xs), min(24576, len(xs)), replace=False)
        xs = np.concatenate([xs[original], np.tile(local_x, (5, 1, 1, 1))])
        ys = np.concatenate([ys[original], np.tile(local_y, (5, 1))])
    gx, gy = mx.meshgrid(mx.arange(PATCH // 2) * 2, mx.arange(PATCH // 2) * 2)
    print("training cropped examples", len(xs), flush=True)

    def loss(model, x, target):
        logits = model(x)
        distance = (target[:, 0, None, None] - gx) ** 2 + (target[:, 1, None, None] - gy) ** 2
        # A compact disk tolerates label rounding and has enough gradient relative to the court.
        positive = distance <= 3.0**2
        labels = positive.astype(mx.float32)
        p = mx.sigmoid(logits)
        focus = mx.where(positive, 20 * (1 - p) ** 2, p**2)
        return mx.mean(focus * (mx.logaddexp(0, logits) - labels * logits))

    value_grad = nn.value_and_grad(model, loss)

    @partial(
        mx.compile, inputs=[model.state, optimizer.state], outputs=[model.state, optimizer.state]
    )
    def step(x, y):
        value, grad = value_grad(model, x, y)
        optimizer.update(model, grad)
        return value

    best = -1
    curve = []
    for epoch in range(1, epochs + 1):
        indices = rng.permutation(len(xs))
        losses = []
        if epoch == max(5, epochs * 2 // 3):
            optimizer.learning_rate = 0.00006 if adapt else 0.0002 if hard else 0.00035
        for start in range(0, len(xs) - 127, 128):
            ids = indices[start : start + 128]
            if hard:
                x, target = augment(xs[ids], ys[ids], rng)
                value = step(mx.array(x), mx.array(target))
            else:
                value = step(mx.array(xs[ids]).astype(mx.float32) / 127.5 - 1, mx.array(ys[ids]))
            mx.async_eval(model.parameters(), optimizer.state, value)
            losses.append(value)
            if len(losses) % 24 == 0:
                mx.eval(losses[-1])
        score = evaluate(model, "val", sample_every=5)
        curve.append({"epoch": epoch, "loss": float(mx.mean(mx.stack(losses))), "val": score})
        print(curve[-1], flush=True)
        if score["hits15"] > best:
            best = score["hits15"]
            model.save_weights(str(run / "best.safetensors"))
        (run / "training.json").write_text(json.dumps(curve, indent=2))
    model.load_weights(str(run / "best.safetensors"))
    for split in ("val", "development"):
        result = evaluate(model, split, save=run)
        (run / f"{split}-summary.json").write_text(json.dumps(result, indent=2))
        print(split, result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["extract", "train", "score"])
    p.add_argument("--split", choices=["train", "val", "development", "test"], default="train")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--hard-negatives", action="store_true")
    p.add_argument("--adapt", choices=[*DEV, "both"])
    p.add_argument("--checkpoint", type=Path)
    args = p.parse_args()
    if args.mode == "extract":
        extract_split(args.split, args.workers)
    elif args.mode == "score":
        from rogernet.models.ball_heatmap import mlx_heatmap

        if args.checkpoint is None:
            p.error("score needs --checkpoint")
        m = mlx_heatmap()
        m.load_weights(str(args.checkpoint))
        result = evaluate(m, args.split, save=args.checkpoint.parent)
        (args.checkpoint.parent / f"{args.split}-summary.json").write_text(
            json.dumps(result, indent=2)
        )
        print(result, flush=True)
    else:
        train(args.epochs, args.hard_negatives or bool(args.adapt), args.adapt)
