# Freeze independent short-context ball endpoint choices before testing new match groups.
import argparse
import json
from pathlib import Path

import numpy as np

from rogernet.acquisition.inventory import sha256_file
from rogernet.data.racketvision import RacketVisionRelease
from rogernet.experiments.cold_start import (
    HORIZONS,
    PRIMARY,
    control,
    error,
    make_data,
    save,
    simple,
)

RIDGE = 64.0
POLICY = {
    "purpose": "Follow-up after the jointly fine-tuned model failed validation. Test the existing half-second specialist and a correction only to the native three-second endpoint. Choose each lead independently and freeze choices before reading its test outcomes.",
    "features": "Last image location, changes between the last three visible positions per second, latest mark age, camera age, and position-times-velocity interactions. Only genuine camera starts used to fit the correction.",
    "ridge": RIDGE,
    "selection": "At +0.5 consider only the unmodified shipping half-second weights with the warm-up bypassed. At +3 use the ridge adjustment only if >=2% lower mean pixel error than unmodified weights. Otherwise consider the unmodified weights. Each proposed lead must be >=5% better than the best of hold, constant velocity and train-location mean with >=30 scored targets across >=10 supplied match groups. Apply exactly the same rule independently on test to each frozen choice. Never replace a rejected test choice with the runner-up.",
    "limits": "This grades image positions, not first contact, player figures or intervening curves. Test groups are the official split. Some have been scored in other project studies, never in selecting this follow-up's choices.",
}


def features(x, age):
    pos = x[:, -3:, :2].astype("f8")
    t = x[:, -3:, 3].astype("f8")
    if not np.all(x[:, -3:, 2] == 1) or (np.diff(t, axis=1) <= 0).any() or (t > 0).any():
        raise ValueError("Need three past visible positions at increasing times")
    speed = np.clip(np.diff(pos, axis=1) / np.diff(t, axis=1)[:, :, None], -3, 3)
    location = 2 * pos[:, -1] - 1
    return np.column_stack(
        (
            location,
            speed[:, 1],
            speed[:, 0],
            t[:, -1],
            age,
            location[:, 1, None] * speed[:, 1],
            location[:, 0, None] * speed[:, 1],
        )
    )


def learn(train, native):
    k = PRIMARY[1]
    eligible = np.isfinite(train["y"][:, k]).all(axis=1)
    z = features(train["x"][eligible], train["age"][eligible])
    center, spread = z.mean(0), z.std(0).clip(0.01)
    design = np.column_stack((np.ones(len(z)), (z - center) / spread))
    y = train["y"][eligible, k] - native[eligible, k]
    # Include the intercept in shrinkage. No tuning on a winning subset of the 49 validation marks.
    coef = np.linalg.solve(design.T @ design + RIDGE * np.eye(design.shape[1]), design.T @ y)
    return {
        "mean": center.tolist(),
        "spread": spread.tolist(),
        "coef": coef.tolist(),
        "training_targets": int(eligible.sum()),
    }


def corrected(d, native, fit):
    z = (features(d["x"], d["age"]) - fit["mean"]) / fit["spread"]
    p = native.copy()
    p[:, PRIMARY[1]] += np.column_stack((np.ones(len(z)), z)) @ np.asarray(fit["coef"])
    return p


def stats(d, bank, k):
    keep = np.isfinite(d["y"][:, k]).all(axis=-1)
    return {
        "horizon_s": HORIZONS[k],
        "targets": int(keep.sum()),
        "groups": len(set(d["g"][keep])),
        "px": {name: float(error(d["y"], p)[k]) for name, p in bank.items()},
    }


def eligible(r, method):
    px = r["px"]
    return bool(
        r["targets"] >= 30
        and r["groups"] >= 10
        and px[method] <= 0.95 * min(px[k] for k in ("hold", "velocity", "training_mean"))
        and (method != "corrected" or px[method] <= 0.98 * px["native"])
    )


def uncertainty(d, bank, k, method):
    # Repeated cutoffs within the same supplied match ID are sampled together.
    keep = np.isfinite(d["y"][:, k]).all(1)
    names = ("hold", "velocity", "training_mean", "native", method)
    errs = {
        n: np.linalg.norm(
            np.broadcast_to(bank[n], d["y"].shape)[keep, k] - d["y"][keep, k], axis=-1
        )
        for n in names
    }
    groups = np.unique(d["g"][keep])
    blocks = [d["g"][keep] == g for g in groups]
    rng = np.random.default_rng(81)
    draws = rng.integers(0, len(blocks), (4000, len(blocks)))
    count = np.array([b.sum() for b in blocks])[draws].sum(1)
    sums = {
        n: np.array([e[b].sum() for b in blocks])[draws].sum(1) / count for n, e in errs.items()
    }
    simple_best = np.minimum.reduce([sums[n] for n in names[:3]])
    return {
        "groups": len(groups),
        "draws": 4000,
        "gain_over_best_simple_pct_95": np.percentile(
            100 * (1 - sums[method] / simple_best), [2.5, 97.5]
        ).tolist(),
        "gain_over_native_px_95": np.percentile(
            sums["native"] - sums[method], [2.5, 97.5]
        ).tolist(),
    }


def run(out, previous, tool, resources):
    out.mkdir(parents=True, exist_ok=False)
    source = json.loads((previous / "result.json").read_text())
    if source["test_opened"] or source["validation_choice"] is not None:
        raise ValueError("This follow-up expects the unsuccessful joint trial")
    p = json.loads((previous / "protocol.json").read_text())
    for m, expected in p["native_model_weights"].items():
        if sha256_file(resources / f"{m}.mlmodelc/weights/weight.bin") != expected:
            raise ValueError("Native control changed")
    save(
        out / "protocol.json",
        {
            **POLICY,
            "joint_selection_sha256": sha256_file(previous / "selection.json"),
            "native_weights": p["native_model_weights"],
            "revision": p["release"],
        },
    )
    release = RacketVisionRelease.open()
    assert release.revision == p["release"]
    train = make_data(release, "train")
    mean = np.nanmean(train["y"], axis=0)
    actual = {k: v[train["real"]] for k, v in train.items() if k != "scheduled"}
    truth = control(actual, tool, resources, out, "train")
    fit = learn(actual, truth)
    save(out / "adjustment.json", fit)
    with np.load(previous / "val-scores.npz", allow_pickle=False) as f:
        val = dict(f)
    assert not set(val["g"]) & set(train["g"])

    def bank(d, n):
        return {**simple(d, mean), "native": n, "corrected": corrected(d, n, fit)}

    vb = bank(val, val["native"])
    rows = [stats(val, vb, k) for k in PRIMARY]
    choices = []
    for k, r in zip(PRIMARY, rows, strict=True):
        order = ["corrected", "native"] if k == 4 else ["native"]
        choices.append(next((m for m in order if eligible(r, m)), None))
    selection = {
        "validation": rows,
        "choices": choices,
        "train_location_mean": mean.tolist(),
        "adjustment_sha256": sha256_file(out / "adjustment.json"),
        "protocol_sha256": sha256_file(out / "protocol.json"),
    }
    save(out / "freeze.json", selection)
    result = {**selection, "test_opened": False}
    if any(choices):
        test = make_data(release, "test")
        assert not (set(test["g"]) & (set(train["g"]) | set(val["g"])))
        native = control(test, tool, resources, out, "test")
        tb = bank(test, native)
        tested = []
        for k, m in zip(PRIMARY, choices, strict=True):
            if m is None:
                tested.append(None)
                continue
            # A rejected validation lead does not receive a published exploratory test score.
            row = stats(
                test, {n: tb[n] for n in {"native", m, "hold", "velocity", "training_mean"}}, k
            )
            tested.append(
                {
                    **row,
                    "frozen_choice": m,
                    "confirmed": eligible(row, m),
                    "paired_group_interval": uncertainty(test, tb, k, m),
                }
            )
        np.savez_compressed(
            out / "verified-inputs.npz", x=test["x"], age=test["age"], native=native
        )
        result.update(
            test_opened=True,
            test=tested,
            test_scheduled=int(test["scheduled"]),
            test_eligible=len(test["x"]),
        )
    save(out / "result.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--joint", type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument(
        "--resources", type=Path, default=Path("build/Local/RogerNet.app/Contents/Resources")
    )
    a = p.parse_args()
    run(a.out, a.joint, a.native, a.resources)
