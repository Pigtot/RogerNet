# Fine-tune a private copy of the long ball Transformer on masked pixel distances.
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from rogernet.experiments.long_ball import (
    RUN,
    SIZE,
    flip,
    load,
    passes_gate,
    predictions,
    save,
    score,
    wrapper,
)
from rogernet.experiments.native_v2 import checkpoint_sha

CONFIGS = [(False, 0.00015), (True, 0.00015), (True, 0.0006)]
BLENDS = [0.5, 0.75, 1.0]
EPOCHS = 32


def compare(old, new, m, g):
    return {
        "groups": len(set(g)),
        "targets": m.sum(0).tolist(),
        "incumbent": old.tolist(),
        "challenger": new.tolist(),
        "gain_pct": float(100 * (1 - new.mean() / old.mean())),
        "passed": passes_gate(old, new),
    }


def select(cache, out):
    out.mkdir(parents=True, exist_ok=False)
    module, sha = wrapper()
    save(
        out / "protocol.json",
        {
            "checkpoint": sha,
            "source": str(RUN),
            "grid": CONFIGS,
            "blends": BLENDS,
            "epochs": EPOCHS,
            "seed": 76,
            "method": "Equal-lead masked Euclidean distance, AdamW, exponential weight averaging, optional horizontal reflection for training and inference. Retain all deployed outputs through 2 seconds.",
            "rule": "Select minimum validation mean across +3,4,5. Require at least 2% improvement on validation and again on official test, improved +3 and no lead over 2% worse.",
        },
    )
    splits = json.loads((RUN / "splits.json").read_text())
    train = load(cache / "train")
    x, _, y, m, g = train
    xv, base, truth, mask, groups = load(cache / "val")
    if set(g) & set(groups) or set(g) != set(splits["train"]) or set(groups) != set(splits["val"]):
        raise ValueError("Cached histories disagree with checkpoint split")
    if np.max(abs(predictions(module, xv) - base)) > 0.05:
        raise ValueError("Starting checkpoint disagrees with deployed long heads")
    old = score(base, truth, mask)
    valid = torch.from_numpy(m)
    target = torch.nan_to_num(torch.from_numpy(y))
    active = valid.any(1).nonzero().flatten()
    weights = len(active) / valid.sum(0) / 3
    best = float("inf")
    history = []
    for augment, lr in CONFIGS:
        torch.manual_seed(76)
        live = copy.deepcopy(module).train()
        avg = copy.deepcopy(live).eval()
        opt = torch.optim.AdamW(live.parameters(), lr=lr, weight_decay=0.01)
        for epoch in range(1, EPOCHS + 1):
            for ids in active[torch.randperm(len(active))].split(128):
                b, t = x[ids], target[ids]
                if augment:
                    use = torch.rand(len(ids), 1, 1) < 0.5
                    b = torch.where(use, flip(b), b)
                    t = torch.where(use, torch.stack((1920 - t[..., 0], t[..., 1]), dim=-1), t)
                delta = live(b)[:, 4:] * SIZE - t
                # Weight visible targets by the inverse training frequency of each lead.
                loss = (delta.norm(dim=-1) * valid[ids] * weights).sum() / len(ids) / 250
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(live.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    for a, p in zip(avg.parameters(), live.parameters(), strict=True):
                        a.lerp_(p, 0.04)
            for mirror in [False, True] if augment else [False]:
                pred = predictions(avg, xv, mirror)
                for blend in BLENDS:
                    new = score(base + blend * (pred - base), truth, mask)
                    trial = dict(
                        epoch=epoch,
                        lr=lr,
                        augment=augment,
                        mirror=mirror,
                        blend=blend,
                        **compare(old, new, mask, groups),
                    )
                    history.append(trial)
                    if new.mean() < best:
                        best = new.mean()
                        selected = trial
                        torch.save(avg.forecaster.state_dict(), out / "winner.pt")
                        print("Validation", selected, flush=True)
            save(out / "grid.json", history)
    save(
        out / "freeze.json",
        {
            "selected": selected,
            "sha256": checkpoint_sha(out / "winner.pt"),
            "training_groups": len(set(g)),
            "training_prefixes": len(g),
            "training_targets": m.sum(0).tolist(),
            "training_prefixes_with_target": len(active),
        },
    )


def evaluate(cache, out):
    frozen = json.loads((out / "freeze.json").read_text())
    choice = frozen["selected"]
    if (
        not choice["passed"]
        or frozen["sha256"] != checkpoint_sha(out / "winner.pt")
        or (out / "test.json").exists()
    ):
        raise ValueError("Need an untested frozen validation winner")
    module, _ = wrapper()
    x, base, y, m, g = load(cache / "test")
    splits = json.loads((RUN / "splits.json").read_text())
    if (
        set(g) & set(splits["train"] + splits["val"])
        or len(set(g)) != 43
        or np.max(abs(predictions(module, x) - base)) > 0.05
    ):
        raise ValueError("Unexpected test groups or baseline")
    module.forecaster.load_state_dict(
        torch.load(out / "winner.pt", map_location="cpu", weights_only=True)
    )
    pred = base + choice["blend"] * (predictions(module, x, choice["mirror"]) - base)
    result = compare(score(base, y, m), score(pred, y, m), m, g)
    delta = np.linalg.norm(pred - y, axis=-1) - np.linalg.norm(base - y, axis=-1)
    ids = sorted(set(g))
    sums = np.stack([np.where(m[g == s], delta[g == s], 0).sum(0) for s in ids])
    count = np.stack([m[g == s].sum(0) for s in ids])
    sample = np.random.default_rng(95).integers(len(ids), size=(10000, len(ids)))
    means = sums[sample].sum(1) / count[sample].sum(1)
    result["paired_group_interval_px"] = np.percentile(means.mean(1), [2.5, 97.5]).tolist()
    save(out / "test.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["select", "test"])
    parser.add_argument("--cache", type=Path, default=Path("outputs/ball-rally-context"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    (select if args.phase == "select" else evaluate)(args.cache, args.out)
