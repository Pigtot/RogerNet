# Train and test timed ball forecasts with short histories from the installed movie detector.
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor
from torch.nn import functional as F

from rogernet.data.dense_openings import LEADS, OUT, ROOT, SIZE, STEPS, collect
from rogernet.models.time_series import InvertedTransformer

RADIUS = float(np.linalg.norm(SIZE) * 0.01)
MODELS = ("Transformer", "Extra Trees")
BASES = ("Training mean", "Last ball", "Damped velocity")


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def mask(d):
    return np.isfinite(d["y"][:, :, 0]) & ~d["old"]


def baseline(d, centres, damping):
    repeat = np.repeat(d["a"][:, None, :], len(LEADS), axis=1)
    mean = np.broadcast_to(centres, repeat.shape)
    velocity = (
        repeat
        + d["v"][:, None, :]
        * (LEADS[None, :] + d["aux"][:, 2, None])[:, :, None]
        * damping[None, :, None]
    )
    return dict(zip(BASES, (mean, repeat, velocity), strict=True))


def offsets(d, centres):
    pivot = np.repeat(d["a"][:, None, :], 3, axis=1)
    pivot[:, 0] += d["v"] * (0.15 + d["aux"][:, 2, None]) * 0.6
    pivot[:, 2] = centres[2]
    return pivot


def train(trainset, val, out):
    torch.set_num_threads(4)
    torch.manual_seed(53)
    centres = np.nanmean(trainset["y"], axis=0)
    vm = mask(val)
    yy = val["y"]
    scales = np.array([0.0, 0.15, 0.35, 0.6, 1.0])
    val_errors = []
    for q in scales:
        v = baseline(val, centres, np.repeat(q, 3))["Damped velocity"]
        val_errors.append(
            [
                np.mean(np.linalg.norm((v[vm[:, j], j] - yy[vm[:, j], j]) * SIZE, axis=-1))
                for j in range(3)
            ]
        )
    damping = scales[np.argmin(val_errors, axis=0)]
    y = trainset["y"] - offsets(trainset, centres)
    valid = np.isfinite(y[:, :, 0])
    norm = np.maximum(0.035, np.nanstd(y, axis=0))
    y = y / norm
    val_y = (val["y"] - offsets(val, centres)) / norm
    transformer = InvertedTransformer(
        3, prefix_steps=STEPS, input_features=8, position_dims=2, d_model=32, heads=4, ff=64
    )
    opt = torch.optim.AdamW(transformer.parameters(), lr=0.001, weight_decay=0.001)
    seq = torch.from_numpy(trainset["seq"])
    labels = torch.from_numpy(np.nan_to_num(y).astype(np.float32))
    mm = torch.from_numpy(valid)
    vs = torch.from_numpy(val["seq"])
    vl = torch.from_numpy(np.nan_to_num(val_y).astype(np.float32))
    mk = torch.from_numpy(vm)
    keep = mm.any(1).nonzero().flatten()
    best = float("inf")
    log = []
    best_epoch = 0
    for epoch in range(1, 27):
        transformer.train()
        for ix in keep[torch.randperm(len(keep))].split(192):
            pred = transformer(seq[ix])
            # Every scored horizon receives comparable weight and no missing target enters loss.
            errs = F.smooth_l1_loss(pred, labels[ix], reduction="none").mean(-1)
            weights = mm[ix]
            loss = ((errs * weights).sum(0) / weights.sum(0).clamp_min(1)).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(transformer.parameters(), 1)
            opt.step()
        transformer.eval()
        with torch.no_grad():
            pred = torch.cat([transformer(batch) for batch in vs.split(512)])
            e = F.smooth_l1_loss(pred, vl, reduction="none").mean(-1)
            v = float(((e * mk).sum(0) / mk.sum(0).clamp_min(1)).mean())
        log.append(v)
        if v < best - 1e-5:
            best, best_epoch = v, epoch
            torch.save(transformer.state_dict(), out / "transformer.pt")
        if epoch - best_epoch >= 5:
            break
    transformer.load_state_dict(torch.load(out / "transformer.pt", weights_only=True))
    trees = []
    features = np.c_[trainset["seq"].reshape(len(y), -1), trainset["aux"]]
    for j in range(3):
        model = ExtraTreesRegressor(
            n_estimators=96, min_samples_leaf=12, max_features=0.7, n_jobs=4, random_state=53 + j
        )
        model.fit(features[valid[:, j]], y[valid[:, j], j])
        trees.append(model)
    (out / "trees.pkl").write_bytes(pickle.dumps(trees))
    fit = {
        "means": centres.tolist(),
        "damping": damping.tolist(),
        "normalizer": norm.tolist(),
        "seed": 53,
        "epochs": len(log),
        "selected_epoch": best_epoch,
        "validation_loss": log,
        "training_windows": len(trainset["seq"]),
        "target_counts": valid.sum(0).tolist(),
    }
    write(out / "fit.json", fit)
    return transformer, trees, fit


def predictions(d, net, trees, fit):
    centres = np.array(fit["means"])
    offset = offsets(d, centres)
    norm = np.array(fit["normalizer"])
    pred = baseline(d, centres, np.array(fit["damping"]))
    net.eval()
    with torch.no_grad():
        u = torch.cat([net(x) for x in torch.from_numpy(d["seq"]).split(512)]).numpy()
    pred["Transformer"] = offset + u * norm
    x = np.c_[d["seq"].reshape(len(u), -1), d["aux"]]
    pred["Extra Trees"] = offset + np.stack([m.predict(x) for m in trees], axis=1) * norm
    return pred


def accuracy(data, j, z, use):
    e = np.linalg.norm((z[use, j] - data["y"][use, j]) * SIZE, axis=1)
    if not len(e):
        return {"mean_px": None, "median_px": None, "p90_px": None, "within_radius": 0}
    return {
        "mean_px": float(e.mean()),
        "median_px": float(np.median(e)),
        "p90_px": float(np.quantile(e, 0.9)),
        "within_radius": int((e <= RADIUS).sum()),
    }


def metrics(d, pr, selected=None, allowed=None):
    idx = np.array([r[2] in allowed if allowed is not None else True for r in d["rec"]])
    sc = [r for r in d["schedule"] if allowed is None or r[2] in allowed]
    output = {}
    for j, h in enumerate(LEADS):
        use = mask(d)[:, j] & idx
        stats = {k: accuracy(d, j, z, use) for k, z in pr.items()}
        base = min(
            BASES,
            key=lambda n: stats[n]["mean_px"] if stats[n]["mean_px"] is not None else float("inf"),
        )
        winner = (
            selected[j]
            if selected
            else min(
                MODELS,
                key=lambda n: (
                    stats[n]["mean_px"] if stats[n]["mean_px"] is not None else float("inf")
                ),
            )
        )
        groups = {r[2] for i, r in enumerate(d["rec"]) if use[i]}
        a, b = stats[base], stats[winner]
        passes = bool(
            sum(use) >= 25
            and len(groups) >= 5
            and b["mean_px"] <= 0.9 * a["mean_px"]
            and b["within_radius"] >= a["within_radius"]
            and b["p90_px"] <= a["p90_px"]
        )
        deltas = []
        prev = None
        gi = {}
        for i, record in enumerate(d["rec"]):
            if not idx[i]:
                continue
            if (
                prev is not None
                and d["rec"][prev][0] == record[0]
                and d["rec"][prev][1] + 1 == record[1]
                and not d["old"][prev, j]
                and not d["old"][i, j]
            ):
                deltas.append(
                    float(np.linalg.norm((pr[winner][i, j] - pr[winner][prev, j]) * SIZE))
                )
            prev = i
            if use[i]:
                gi.setdefault(record[2], []).append(i)
        ges = [
            np.mean(np.linalg.norm((pr[winner][ii, j] - d["y"][ii, j]) * SIZE, axis=1))
            - np.mean(np.linalg.norm((pr[base][ii, j] - d["y"][ii, j]) * SIZE, axis=1))
            for ii in gi.values()
        ]
        rng = np.random.default_rng(55)
        ci = (
            np.quantile(
                rng.choice(ges, (2000, len(ges)), replace=True).mean(1), [0.025, 0.975]
            ).tolist()
            if ges
            else None
        )
        output[str(h)] = {
            "direct_targets": sum(bool(s[4 + j]) for s in sc),
            "already_available": sum(bool(s[4 + j] and s[7 + j]) for s in sc),
            "additional_scored": int(use.sum()),
            "groups_with_additions": len(groups),
            "all_possible_ticks": len(sc),
            "additional_issue_ticks": int((idx & ~d["old"][:, j]).sum()),
            "selected": winner,
            "strongest_simple": base,
            "scores": stats,
            "gate": passes,
            "mean_revision_px": float(np.mean(deltas)) if deltas else None,
            "adjacent_issue_pairs": len(deltas),
            "equal_group_mean_delta_px": float(np.mean(ges)) if ges else None,
            "group_bootstrap_95pct_delta_px": ci,
        }
    return output


def save_rows(out, part, d, pred, winners):
    rows = []
    for i, (clip, tick, group, _) in enumerate(d["rec"]):
        for j, h in enumerate(LEADS):
            if d["old"][i, j] or not np.isfinite(d["y"][i, j]).all():
                continue
            rows.append(
                {
                    "clip": clip,
                    "group": group,
                    "tick": int(tick),
                    "lead": h,
                    "mark": d["y"][i, j].tolist(),
                    "prediction": pred[winners[j]][i, j].tolist(),
                    "all_predictions": {k: z[i, j].tolist() for k, z in pred.items()},
                }
            )
    write(out / (part + "-scored.json"), rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT / "study")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.limit and a.out == OUT / "study":
        raise ValueError("Use a separate output directory for a smoke run.")

    def get(k):
        print("Preparing " + k, flush=True)
        return collect(k, limit=a.limit)

    tr, va = get("train"), get("val")
    net, trees, fit = train(tr, va, a.out)
    pv = predictions(va, net, trees, fit)
    val = metrics(va, pv)
    winners = [v["selected"] for v in val.values()]
    freeze = {
        "selected": winners,
        "model_hashes": {
            n: hashlib.sha256((a.out / n).read_bytes()).hexdigest()
            for n in ["transformer.pt", "trees.pkl", "fit.json"]
        },
        "protocol": hashlib.sha256(
            (ROOT / "docs/benchmarks/dense-openings-protocol.json").read_bytes()
        ).hexdigest(),
    }
    write(a.out / "freeze.json", freeze)
    save_rows(a.out, "val", va, pv, winners)
    report = {"freeze": freeze, "fit": fit, "val": val}
    # The frozen choice for each horizon is diagnostic if it missed validation. No later
    # score may select a different weight, baseline or architecture for deployment.
    for part in ("test", "atp"):
        ds = get(part)
        pr = predictions(ds, net, trees, fit)
        report[part] = metrics(ds, pr, winners)
        save_rows(a.out, part, ds, pr, winners)
        if part == "atp":
            from rogernet.evaluation.ball_tracking import HELD_OUT

            report["atp8"] = metrics(ds, pr, winners, HELD_OUT)
    report["release_horizons"] = [
        float(k) for k in val if all(report[s][k]["gate"] for s in ("val", "test", "atp8"))
    ]
    write(a.out / "results.json", report)
    print(
        json.dumps(
            {
                part: {
                    k: [
                        r["selected"],
                        r["additional_scored"],
                        r["scores"][r["selected"]]["mean_px"],
                        r["scores"][r["strongest_simple"]]["mean_px"],
                        r["gate"],
                    ]
                    for k, r in report[part].items()
                }
                for part in ("val", "test", "atp8")
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
