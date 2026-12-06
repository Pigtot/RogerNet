# Check and fine-tune three-second forecast revisions at a shared movie timestamp.
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from rogernet.data.racketvision import RacketVisionSpec, load_racketvision
from rogernet.experiments.long_ball import (
    RUN,
    SIZE,
    load,
    passes_gate,
    predictions,
    save,
    score,
    wrapper,
)
from rogernet.experiments.native_v2 import checkpoint_sha

LAMBDAS = [0.05, 0.2, 0.6]
EPOCHS = 20
PROTOCOL = {
    "grid": LAMBDAS,
    "epochs": EPOCHS,
    "seed": 79,
    "lr": 0.00015,
    "blend": [0.5, 1.0],
    "alignment": "Compare the old +3 endpoint to the newer three-second ribbon at the SAME movie time. Reproduce the native sampled Hermite chords from +2 to +3.",
    "pairs": "Every consecutive issue 0 < gap <= 180 ms in one clip. Each native window lies inside a single camera segment over [-1,+5], so such close consecutive windows cannot bridge a camera cut.",
    "screen": "Only train pair penalties on continuing motion with a new mark, three recent successive visible marks, last two marks both over 120 px from nearest annotated racket keypoints. No trusted contact timestamps. This screen can miss contacts.",
    "gate": "Same full coverage. Require >=10% lower mean revision both overall and screened, no worse overall p95, >=90% retained within-clip endpoint spread and mean +2 to +3 travel, >=2% lower equal-lead mean error, better +3 and no lead >2% worse. Choose lowest error among passing validation candidates, else lowest error among all for diagnosis only. Repeat gate on official test only after validation success.",
}


def near_three(p1, p2, p3, gap):
    # Final interval of the displayed three-second ribbon. Equal one-second knot gaps
    # give a harmonic slope at +2 and the last secant at +3. Match the rendered chords.
    a, b = p2 - p1, p3 - p2
    valid = a * b > 0
    m = torch.where(valid, 2 * a * b / torch.where(valid, a + b, torch.ones_like(a)), 0.0)
    count = (b.norm(dim=-1, keepdim=True) / 5).ceil().clamp(4, 48)
    scaled = (1 - gap[:, None]) * count
    lower = scaled.floor()

    def point(u):
        v = 1 - u
        return (1 + 2 * u) * v * v * p2 + u * u * (3 - 2 * u) * p3 + u * v * (v * m - u * b)

    return torch.lerp(point(lower / count), point((lower + 1) / count), scaled - lower)


def pairs(rows):
    times = rows["t0"]
    elapsed = np.diff(times)
    i = np.flatnonzero(
        (rows["clip_id"][1:] == rows["clip_id"][:-1]) & (elapsed > 0) & (elapsed <= 0.18)
    )
    # A new mark must continue the same movement without a large turn or speed change.
    # Use nothing beyond the second issue. Never pass the screening metadata into the net.
    screen = []
    for k in i:
        j = k + 1
        t = rows["prefix_t"][j, -3:] + times[j]
        xy = rows["prefix_obs"][j, -3:]
        racket = rows["prefix_racket"][j, -2:]
        if not (
            np.isfinite(xy).all()
            and t[1] <= times[k] + 1e-7 < t[2]
            and times[j] - t[2] <= 0.13
            and times[k] - t[1] <= 0.13
            and np.all((np.diff(t) > 0) & (np.diff(t) <= 0.23))
        ):
            screen.append(False)
            continue
        distances = np.linalg.norm(racket - xy[-2:, None, :], axis=-1)
        if not np.all(np.isfinite(distances).any(1)) or np.nanmin(distances) <= 120:
            screen.append(False)
            continue
        v, w = np.diff(xy, axis=0) / np.diff(t)[:, None]
        a, b = np.linalg.norm(v), np.linalg.norm(w)
        screen.append(bool(min(a, b) > 70 and 0.45 * a <= b <= 2.2 * a and v @ w > 0.8 * a * b))
    return i, elapsed[i].astype("f4"), np.array(screen, dtype=bool)


def prepare(cache, out, splits):
    spec = yaml.safe_load(Path("configs/m2_racketvision_long_v2.yaml").read_text())["window"]
    spec["include_racket"] = True
    study = load_racketvision(RacketVisionSpec(**spec), splits=tuple(splits))
    for split in splits:
        rows = study.windows[split]
        x, _base, y, m, g = load(cache / split)
        expected = np.concatenate(
            (
                np.nan_to_num(rows["prefix_obs"] / SIZE.numpy()),
                rows["prefix_mask"][..., None],
                rows["prefix_t"][..., None],
            ),
            axis=-1,
        )
        np.testing.assert_allclose(x.numpy(), expected, atol=1e-6)
        np.testing.assert_equal(rows["match_id"], g)
        np.testing.assert_equal(rows["future_true"][:, 4:], y)
        np.testing.assert_equal(rows["future_mask"][:, 4:], m)
        i, dt, keep = pairs(rows)
        if not keep.any():
            raise ValueError("No screened pairs")
        np.savez(out / (split + ".npz"), i=i, dt=dt, keep=keep, clip=rows["clip_id"])
        print(split, len(i), keep.sum(), flush=True)


def dataset(cache, out, split):
    folder = cache / split
    x, base, y, m, g = load(folder)
    short = np.fromfile(folder / "native.f32", dtype="f4").reshape(-1, 7, 2)[:, 2:4] * SIZE.numpy()
    with np.load(out / (split + ".npz")) as f:
        i, dt, keep, clip = [f[k] for k in ("i", "dt", "keep", "clip")]
    # Subtract the within-clip mean to detect collapse to a static endpoint.
    _, inverse = np.unique(clip, return_inverse=True)
    return {
        "x": x,
        "base": base,
        "y": y,
        "m": m,
        "g": g,
        "short": torch.tensor(short),
        "i": i,
        "dt": torch.tensor(dt),
        "keep": keep,
        "clip": inverse,
    }


def metrics(d, pred):
    if pred.shape != d["base"].shape or not np.isfinite(pred).all():
        raise ValueError("All issues and leads are required")
    i = d["i"]
    j = i + 1
    end = torch.tensor(pred[:, 0])
    aligned = near_three(d["short"][j, 0], d["short"][j, 1], end[j], d["dt"])
    shift = (end[i] - aligned).norm(dim=1).numpy()
    c = d["clip"]
    centers = np.stack(
        [np.bincount(c, weights=axis) / np.bincount(c) for axis in pred[:, 0].T], axis=1
    )

    def summary(v):
        return {
            "count": len(v),
            "mean": float(np.mean(v)),
            "median": float(np.median(v)),
            "p95": float(np.percentile(v, 95)),
        }

    return {
        "issues": len(end),
        "groups": len(set(d["g"])),
        "visible": d["m"].sum(0).tolist(),
        "miss": score(pred, d["y"], d["m"]).tolist(),
        "all": summary(shift),
        "screened": summary(shift[d["keep"]]),
        "within_clip_spread": float(np.linalg.norm(pred[:, 0] - centers[c], axis=1).mean()),
        "travel": float((end - d["short"][:, 1]).norm(dim=1).mean()),
        "mean_gap_ms": float(1000 * d["dt"].mean()),
    }


def accept(old, new):
    return bool(
        new["issues"] == old["issues"]
        and new["visible"] == old["visible"]
        and all(
            new[k]["count"] == old[k]["count"] and new[k]["mean"] <= 0.90 * old[k]["mean"]
            for k in ("all", "screened")
        )
        and new["all"]["p95"] <= old["all"]["p95"]
        and all(new[k] >= 0.90 * old[k] for k in ("within_clip_spread", "travel"))
        and passes_gate(np.array(old["miss"]), np.array(new["miss"]))
    )


def train_epochs(net, t, weight):
    active = torch.tensor(np.flatnonzero(t["m"].any(1)))
    weights = len(active) / torch.tensor(t["m"]).sum(0) / 3
    truth = torch.nan_to_num(torch.tensor(t["y"]))
    mask = torch.tensor(t["m"])
    pairs_idx = torch.tensor(np.flatnonzero(t["keep"]))
    all_i = torch.tensor(t["i"])
    torch.manual_seed(79)
    live = copy.deepcopy(net).train()
    avg = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(live.parameters(), lr=PROTOCOL["lr"])
    for epoch in range(1, EPOCHS + 1):
        for ids in active[torch.randperm(len(active))].split(128):
            # Independent causal forwards. Pair coupling exists only in the training loss.
            slots = pairs_idx[torch.randint(len(pairs_idx), (64,))]
            i = all_i[slots]
            j = i + 1
            xyz = live(t["x"][torch.cat((ids, i, j))])[:, 4:] * SIZE
            forecast, earlier, later = xyz.split([len(ids), len(i), len(j)])
            aligned = near_three(t["short"][j, 0], t["short"][j, 1], later[:, 0], t["dt"][slots])
            revision = (earlier[:, 0] - aligned).norm(dim=1).mean()
            error = ((forecast - truth[ids]).norm(dim=-1) * mask[ids] * weights).sum() / len(ids)
            loss = (error + weight * revision) / 250
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(live.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for a, p in zip(avg.parameters(), live.parameters(), strict=True):
                    a.lerp_(p, 0.04)
        yield epoch, avg


def fit(cache, out):
    out.mkdir(parents=True, exist_ok=False)
    net, sha = wrapper()
    save(out / "protocol.json", {**PROTOCOL, "checkpoint": sha})
    prepare(cache, out, ["train", "val"])
    t, v = [dataset(cache, out, s) for s in ("train", "val")]
    if set(t["g"]) & set(v["g"]):
        raise ValueError("Overlapping groups")
    for d in [t, v]:
        if np.max(abs(predictions(net, d["x"]) - d["base"])) > 0.05:
            raise ValueError("Unexpected native baseline")
    old = metrics(v, v["base"])
    save(out / "baseline.json", {"train": metrics(t, t["base"]), "val": old})
    print("baseline", old, flush=True)
    best = (True, float("inf"))
    trials = []
    for weight in LAMBDAS:
        for epoch, avg in train_epochs(net, t, weight):
            pred = predictions(avg, v["x"])
            for blend in PROTOCOL["blend"]:
                new = metrics(v, v["base"] + blend * (pred - v["base"]))
                passed = accept(old, new)
                trial = {
                    "lambda": weight,
                    "epoch": epoch,
                    "blend": blend,
                    "passed": passed,
                    "val": new,
                }
                trials.append(trial)
                rank = (not passed, float(np.mean(new["miss"])))
                if rank < best:
                    best = rank
                    selected = trial
                    torch.save(avg.forecaster.state_dict(), out / "winner.pt")
            save(out / "grid.json", trials)
        print("after", weight, "best", selected, flush=True)
    save(out / "freeze.json", {"selection": selected, "sha256": checkpoint_sha(out / "winner.pt")})


def confirm(cache, out):
    f = json.loads((out / "freeze.json").read_text())
    s = f["selection"]
    if (
        not s["passed"]
        or checkpoint_sha(out / "winner.pt") != f["sha256"]
        or (out / "test.json").exists()
    ):
        raise ValueError("Only an untested frozen validation success may advance")
    prepare(cache, out, ["test"])
    d = dataset(cache, out, "test")
    split = json.loads((RUN / "splits.json").read_text())
    if set(d["g"]) & set(split["train"] + split["val"]):
        raise ValueError("Overlapping groups")
    net, _ = wrapper()
    net.forecaster.load_state_dict(
        torch.load(out / "winner.pt", weights_only=True, map_location="cpu")
    )
    old = metrics(d, d["base"])
    new = metrics(d, d["base"] + s["blend"] * (predictions(net, d["x"]) - d["base"]))
    save(out / "test.json", {"baseline": old, "candidate": new, "passed": accept(old, new)})


def parity(cache, out):
    """Emit all validation pairs for the headless Swift ribbon replay."""
    d = dataset(cache, out, "val")
    j = d["i"] + 1
    p1, p2 = d["short"][j, 0], d["short"][j, 1]
    p3 = torch.tensor(d["base"][j, 0])
    expected = near_three(p1, p2, p3, d["dt"])
    np.savetxt(sys.stdout, torch.cat((p1, p2, p3, d["dt"][:, None], expected), dim=1).numpy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["fit", "confirm", "parity"])
    parser.add_argument("--cache", type=Path, default=Path("outputs/ball-rally-context"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    {"fit": fit, "confirm": confirm, "parity": parity}[args.phase](args.cache, args.out)
