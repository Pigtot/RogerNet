# Independently confirm one validation-selected stability tradeoff after the accuracy gate failed.
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rogernet.experiments.ball_consistency import (
    dataset,
    metrics,
    near_three,
    prepare,
    train_epochs,
)
from rogernet.experiments.long_ball import RUN, predictions, save, wrapper
from rogernet.experiments.native_v2 import checkpoint_sha

CHOICE = {"lambda": 0.2, "epoch": 15, "blend": 0.5}
RULE = "Validation-informed stability objective only. Require >=8% lower mean AND p95 revisions across all matched pairs, >=90% retained within-clip spatial spread, all issues and pairs retained, <=1% worse miss at each +3/+4/+5. Screened pairs are a sensitivity check. This does not supersede the failed accuracy trial."


def passed(old, new):
    return bool(
        old["issues"] == new["issues"]
        and old["visible"] == new["visible"]
        and all(old[k]["count"] == new[k]["count"] for k in ("all", "screened"))
        and all(new["all"][k] <= 0.92 * old["all"][k] for k in ("mean", "p95"))
        and new["within_clip_spread"] >= 0.9 * old["within_clip_spread"]
        and np.all(np.array(new["miss"]) <= 1.01 * np.array(old["miss"]))
    )


def read(p):
    return json.loads(p.read_text())


def freeze(cache, previous, out):
    out.mkdir(parents=True, exist_ok=False)
    net, sha = wrapper()
    (chosen,) = [
        r for r in read(previous / "grid.json") if all(r[k] == v for k, v in CHOICE.items())
    ]
    save(
        out / "protocol.json",
        {
            "rule": RULE,
            "choice": CHOICE,
            "original_sha": sha,
            "original_grid": checkpoint_sha(previous / "grid.json"),
            "bootstrap": "10000 paired group resamples, seed 14, percentile 95% interval of proportional revision reduction.",
        },
    )
    # The accuracy study retained only its own winner. Recreate this exact epoch from
    # the same seed, requiring bit-identical validation scores before opening test data.
    train, val = [dataset(cache, previous, s) for s in ("train", "val")]
    for epoch, avg in train_epochs(net, train, CHOICE["lambda"]):
        if epoch == CHOICE["epoch"]:
            break
    old = metrics(val, val["base"])
    new = metrics(val, val["base"] + CHOICE["blend"] * (predictions(avg, val["x"]) - val["base"]))
    if new != chosen["val"] or not passed(old, new):
        raise ValueError("Validation replay mismatch or stability gate failed")
    torch.save(avg.forecaster.state_dict(), out / "steady.pt")
    save(
        out / "freeze.json",
        {
            "protocol_sha": checkpoint_sha(out / "protocol.json"),
            "sha": checkpoint_sha(out / "steady.pt"),
            "baseline": old,
            "candidate": new,
            "stability_passed": True,
            "original_accuracy_passed": chosen["passed"],
        },
    )


def revisions(d, p):
    i = d["i"]
    j = i + 1
    end = torch.tensor(p[:, 0])
    return (
        (end[i] - near_three(d["short"][j, 0], d["short"][j, 1], end[j], d["dt"]))
        .norm(dim=1)
        .numpy()
    )


def interval(g, a, b):
    groups = [np.flatnonzero(g == k) for k in np.unique(g)]
    rng = np.random.default_rng(14)
    samples = []
    for row in rng.integers(len(groups), size=(10000, len(groups))):
        ids = np.concatenate([groups[k] for k in row])
        x, y = a[ids], b[ids]
        samples.append(
            [
                100 * (1 - y.mean() / x.mean()),
                100 * (1 - np.percentile(y, 95) / np.percentile(x, 95)),
            ]
        )
    return {
        "groups": len(groups),
        "mean_and_p95_reduction_pct_intervals": np.percentile(
            samples, [2.5, 97.5], axis=0
        ).T.tolist(),
    }


def confirm(cache, out):
    f = read(out / "freeze.json")
    p = read(out / "protocol.json")
    net, sha = wrapper()
    if (
        p["choice"] != CHOICE
        or p["rule"] != RULE
        or p["original_sha"] != sha
        or not f["stability_passed"]
        or f["sha"] != checkpoint_sha(out / "steady.pt")
        or f["protocol_sha"] != checkpoint_sha(out / "protocol.json")
        or (out / "test.json").exists()
    ):
        raise ValueError("Only an untested, unchanged validation choice is eligible")
    prepare(cache, out, ["test"])
    d = dataset(cache, out, "test")
    split = read(RUN / "splits.json")
    if len(set(d["g"])) != 43 or set(d["g"]) & set(split["train"] + split["val"]):
        raise ValueError("Unexpected groups")
    if np.max(abs(predictions(net, d["x"]) - d["base"])) > 0.05:
        raise ValueError("Unexpected baseline")
    net.forecaster.load_state_dict(
        torch.load(out / "steady.pt", weights_only=True, map_location="cpu")
    )
    pred = d["base"] + CHOICE["blend"] * (predictions(net, d["x"]) - d["base"])
    old, new = metrics(d, d["base"]), metrics(d, pred)
    a, b = revisions(d, d["base"]), revisions(d, pred)
    g = d["g"][d["i"]]
    k = d["keep"]
    report = {
        "baseline": old,
        "candidate": new,
        "stability_passed": passed(old, new),
        "all": interval(g, a, b),
        "screened": interval(g[k], a[k], b[k]),
    }
    save(out / "test.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["freeze", "confirm"])
    parser.add_argument("--cache", type=Path, default=Path("outputs/ball-rally-context"))
    parser.add_argument("--previous", type=Path, default=Path("outputs/ball-consistency-dec5"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.phase == "freeze":
        freeze(args.cache, args.previous, args.out)
    else:
        confirm(args.cache, args.out)
