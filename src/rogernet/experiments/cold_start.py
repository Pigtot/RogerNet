# Forecast ball positions during the first second of a camera shot, using actual sparse broadcast marks.
import argparse
import copy
import itertools
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from rogernet.acquisition.inventory import sha256_file
from rogernet.data.racketvision import RacketVisionRelease, cut_frames
from rogernet.experiments.long_ball import SIZE, flip, wrapper
from rogernet.experiments.native_export import HORIZONS

AGES = (0.27, 0.40, 0.53, 0.67, 0.80, 0.93)
SCALE = np.array([1920, 1080], dtype="f4")
PRIMARY = [1, 4]  # half a second for the current shot and three seconds for the rally view
SEED = 81
POLICY = {
    "ages_seconds": AGES,
    "horizons_seconds": HORIZONS,
    "eligibility": "Three visible measured positions at least 0.12 s apart, latest within 0.10 s. Actual scene age under one second. No post-cut positions from a previous camera.",
    "labels": "Nearest visible manual ball mark within 60 ms of the nominal lead, in the same camera shot, after issue. No interpolated target.",
    "training": "12 epochs, AdamW 0.00015, horizontal reflection; observed camera starts plus simulated resets spaced 1.5 s apart only in training. Fourfold weight for actual scene starts. Equal validation priority to +0.5 s and +3 s.",
    "selection": "Lowest mean of validation pixel miss divided by the ungated native control at the two primary leads. Retain candidate only if at least 2% better on one and at most 2% worse on the other, and at least 5% below the best simple baseline at both. Otherwise evaluate the ungated native weights only if they clear the simple-baseline rule at both leads.",
    "confirmation": "Same rules on untouched short-window official test cases. Require at least 30 marked targets from 10 groups per primary lead in both splits. Automated marks and physical bounce targets are not part of this test.",
}


def save(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


def prefix(times, xy, start, at):
    # Detector outputs do not contain hidden annotations. Packing matches Swift's raw
    # backwards thinning, top-left normalization and left padding before the first mark.
    hi = np.searchsorted(times, at, side="right")
    lo = np.searchsorted(times, start)
    marks, last = [], np.inf
    for j in range(hi - 1, lo - 1, -1):
        if not np.isfinite(xy[j]).all() or last - times[j] < 0.12 - 1e-6:
            continue
        marks.append(j)
        last = times[j]
        if len(marks) == 8:
            break
    if len(marks) < 3 or at - times[marks[0]] > 0.1 + 1e-10:
        return None
    idx = marks[::-1]
    x = np.zeros((8, 4), dtype="f4")
    x[:, 3] = -1
    x[-len(idx) :, :2] = xy[idx] / SCALE
    x[-len(idx) :, 2] = 1
    x[-len(idx) :, 3] = times[idx] - at
    return x


def targets(times, xy, end, at):
    y = np.full((len(HORIZONS), 2), np.nan, dtype="f4")
    for i, h in enumerate(HORIZONS):
        if at + h > end + 1e-5:
            continue
        # No position before the issue or after the scene end can grade a prediction.
        ids = np.flatnonzero((times > at) & (times <= end) & np.isfinite(xy).all(1))
        if len(ids):
            j = ids[np.abs(times[ids] - at - h).argmin()]
            if abs(times[j] - at - h) <= 0.06 + 1e-9:
                y[i] = xy[j]
    return y


def make_data(release, split):
    def clip_rows(pair):
        clip = release.clip(*pair)
        if (clip.width, clip.height) != tuple(SCALE):
            raise ValueError("Unexpected image dimensions")
        clock, marks = clip.times_s, clip.times_s[clip.label_frames]
        bounds = np.unique(np.r_[0, cut_frames(clock, clip.cuts_s), len(clock)])
        rows, scheduled = [], 0
        for a, b in itertools.pairwise(bounds):
            starts = [a]
            if split == "train":
                starts = np.unique(
                    np.r_[a, np.searchsorted(clock, np.arange(clock[a] + 1.5, clock[b - 1], 1.5))]
                )
            for start in starts:
                issues = np.unique(np.searchsorted(clock, clock[start] + np.array(AGES) - 1e-5))
                for i in issues:
                    if i >= b or clock[i] - clock[start] >= 1:
                        continue
                    scheduled += 1
                    x = prefix(marks, clip.label_xy, clock[start], clock[i])
                    if x is not None:
                        y = targets(marks, clip.label_xy, clock[b - 1], clock[i])
                        rows.append(
                            (
                                x,
                                y,
                                pair[0],
                                start == a,
                                clip.clip_id,
                                int(i),
                                clock[i] - clock[start],
                            )
                        )
        return rows, scheduled

    with ThreadPoolExecutor(max_workers=4) as pool:
        batches = list(pool.map(clip_rows, release.groups[split]))
    rows = [r for batch, _ in batches for r in batch]
    if not rows:
        raise ValueError(f"No cold starts in {split}")
    return {
        **dict(
            zip(
                ("x", "y", "g", "real", "clip", "frame", "age"),
                map(np.asarray, zip(*rows, strict=True)),
                strict=True,
            )
        ),
        "scheduled": sum(n for _, n in batches),
    }


def control(d, tool, resources, out, split):
    inputs, outputs = out / f"{split}-inputs.f32", out / f"{split}-native.f32"
    d["x"].tofile(inputs)
    subprocess.run(
        [str(tool.resolve()), str(resources.resolve()), str(inputs), str(outputs)], check=True
    )
    return np.fromfile(outputs, dtype="f4").reshape(len(d["x"]), len(HORIZONS), 2) * SCALE


def simple(d, training_mean):
    x = d["x"]
    hold = x[:, -1:, :2] * SCALE
    dt = x[:, -1:, 3:4] - x[:, -2:-1, 3:4]
    v = (hold - x[:, -2:-1, :2] * SCALE) / dt
    cv = hold + (np.array(HORIZONS)[None, :, None] - x[:, -1:, 3:4]) * v
    return {"hold": hold, "velocity": cv, "training_mean": training_mean}


def error(y, p):
    return np.nanmean(np.linalg.norm(p - y, axis=-1), axis=0)


def report(d, named):
    valid = np.isfinite(d["y"]).all(axis=-1)
    return {
        "scheduled": int(d["scheduled"]),
        "issued": len(d["y"]),
        "visible": valid.sum(0).tolist(),
        "groups_per_horizon": [len(set(d["g"][m])) for m in valid.T],
        "mean_px": {key: error(d["y"], p).tolist() for key, p in named.items()},
    }


def choose(r):
    e = {k: np.array(v)[PRIMARY] for k, v in r["mean_px"].items()}
    easy = np.minimum.reduce([e[k] for k in ("hold", "velocity", "training_mean")])
    enough = np.all(np.array(r["visible"])[PRIMARY] >= 30) and np.all(
        np.array(r["groups_per_horizon"])[PRIMARY] >= 10
    )
    improves = np.min(e["tuned"] / e["native"]) <= 0.98 and np.max(e["tuned"] / e["native"]) <= 1.02
    if enough and improves and np.all(e["tuned"] <= easy * 0.95):
        return "tuned"
    if enough and np.all(e["native"] <= easy * 0.95):
        return "native"
    return None


@torch.no_grad()
def predict(model, x):
    model.eval()
    return (torch.cat([model(batch) for batch in torch.from_numpy(x).split(512)]) * SIZE).numpy()


def run(path, tool, resources):
    path.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    release = RacketVisionRelease.open()
    model, sha = wrapper()
    base = copy.deepcopy(model)
    save(
        path / "protocol.json",
        {
            **POLICY,
            "seed": SEED,
            "starting_checkpoint": sha,
            "release": release.revision,
            "native_model_weights": {
                m: sha256_file(resources / f"{m}.mlmodelc/weights/weight.bin")
                for m in ("LongForecast", "HalfSecondForecast")
            },
        },
    )
    train, val = (make_data(release, split) for split in ("train", "val"))
    assert not (set(train["g"]) & set(val["g"]))
    print("train, validation eligible", len(train["x"]), len(val["x"]), flush=True)
    avg = np.nanmean(train["y"], axis=0)
    native = control(val, tool, resources, path, "val")
    baselines = {
        **simple(val, avg),
        "native": native,
        "starting_checkpoint": predict(base, val["x"]),
    }
    ref = error(val["y"], native)[PRIMARY]
    x = torch.from_numpy(train["x"])
    y = torch.from_numpy(train["y"])
    mask = torch.isfinite(y[..., 0])
    yy = y.nan_to_num()
    real_weight = torch.where(torch.from_numpy(train["real"]), 4.0, 1.0)
    # Scale loss by a fixed training-only unit (250 px), independently balancing target counts.
    balance = (real_weight[:, None] * mask).sum(0).clamp_min(1).reciprocal()
    balance *= len(x)
    optim = torch.optim.AdamW(model.parameters(), lr=0.00015, weight_decay=0.0001)
    gen = torch.Generator().manual_seed(SEED)
    best, history = float("inf"), []
    for epoch in range(13):
        if epoch:
            model.train()
            for ix in torch.randperm(len(x), generator=gen).split(256):
                b, target = x[ix], yy[ix]
                if torch.rand((), generator=gen) < 0.5:
                    b = flip(b)
                    target = torch.stack((SIZE[0] - target[..., 0], target[..., 1]), dim=-1)
                dist = torch.linalg.vector_norm(model(b) * SIZE - target, dim=-1)
                loss = (dist * mask[ix] * balance * real_weight[ix, None]).mean() / 250
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
        p = predict(model, val["x"])
        errs = error(val["y"], p)
        history.append(errs.tolist())
        value = np.mean(errs[PRIMARY] / ref)
        if value < best:
            best, best_epoch, selected, state = value, epoch, p, copy.deepcopy(model.state_dict())
    torch.save(state, path / "selected.pt")
    record = report(val, {**baselines, "tuned": selected})
    method = choose(record)
    result = {
        "protocol_sha256": sha256_file(path / "protocol.json"),
        "selected_sha256": sha256_file(path / "selected.pt"),
        "selected_epoch": best_epoch,
        "training_eligible": len(x),
        "training_real_starts_eligible": int(train["real"].sum()),
        "validation": record,
        "validation_choice": method,
        "validation_epoch_miss_px": history,
    }
    save(path / "selection.json", result)
    np.savez_compressed(path / "val-scores.npz", **val, native=native, tuned=selected)
    if method:
        test = make_data(release, "test")
        assert not (set(test["g"]) & (set(val["g"]) | set(train["g"])))
        native = control(test, tool, resources, path, "test")
        model.load_state_dict(state)
        predicted = predict(model, test["x"])
        tested = report(test, {**simple(test, avg), "native": native, "tuned": predicted})
        # Test confirmation can reject the frozen choice, never select another checkpoint or method.
        if method == "native":
            refset = copy.deepcopy(tested)
            refset["mean_px"]["tuned"] = refset["mean_px"]["native"]
            confirmed = choose(refset) == "native"
        else:
            confirmed = choose(tested) == "tuned"
        result.update(test=tested, confirmed=confirmed)
        np.savez_compressed(path / "test-scores.npz", **test, native=native, tuned=predicted)
    result["test_opened"] = method is not None
    save(path / "result.json", result)
    print(
        "choice:", method, "confirmed:", result.get("confirmed"), "epochs:", best_epoch, flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument(
        "--resources", type=Path, default=Path("build/Local/RogerNet.app/Contents/Resources")
    )
    a = p.parse_args()
    run(a.out, a.native, a.resources)
