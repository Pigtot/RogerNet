# Fit causal residual corrections to the app's three longest ball forecasts and test one frozen winner.
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import joblib
import numpy as np
import yaml
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

from rogernet.data.racketvision import RacketVisionRelease, RacketVisionSpec, load_racketvision
from rogernet.experiments.long_ball import passes_gate, save, score

SIZE = np.array([1920, 1080])
WEIGHTS = [0.25, 0.5, 0.75, 1.0]


def inputs(work, splits, resources):
    spec = RacketVisionSpec(
        **yaml.safe_load(Path("configs/m2_racketvision_long_v2.yaml").read_text())["window"]
    )
    study = load_racketvision(spec, splits=tuple(splits))
    for split, rows in study.windows.items():
        folder = work / split
        folder.mkdir(parents=True, exist_ok=True)
        native = np.concatenate(
            (
                np.nan_to_num(rows["prefix_obs"] / SIZE),
                rows["prefix_mask"][:, :, None],
                rows["prefix_t"][:, :, None],
            ),
            axis=-1,
        )
        native.astype("f4").tofile(folder / "input.f32")
        np.savez_compressed(
            folder / "labels.npz",
            y=rows["future_true"],
            mask=rows["future_mask"],
            group=rows["match_id"].astype(str),
        )
        subprocess.run(
            [work / "export-prefixes", resources, folder / "input.f32", folder / "native.f32"],
            check=True,
        )


def design(rows, native):
    # All positions are normalized absolute image coordinates, including the deployed specialist.
    features = []
    for row, output in zip(rows, native, strict=True):
        visible = row[row[:, 2] > 0.5]
        xy = visible[:, :2]
        time = visible[:, 3]
        last = xy[-1]
        velocity = np.diff(xy, axis=0) / np.maximum(0.016, np.diff(time)[:, None])
        mean_v = (last - xy[0]) / max(0.02, time[-1] - time[0])
        end_v = np.clip(velocity[-1], -3, 3)
        start_v = np.clip(velocity[0], -3, 3)
        fingerprint = np.stack(
            [np.interp([-0.85, -0.60, -0.35, -0.15], time, xy[:, i]) for i in (0, 1)]
        ).T
        features.append(
            np.r_[
                last,
                mean_v,
                end_v,
                start_v,
                (last - xy[0]),
                time[-1] - time[0],
                len(xy) / 8,
                time[-1],
                np.ptp(xy, axis=0),
                np.median(velocity, axis=0),
                np.mean(np.abs(velocity), axis=0),
                (fingerprint - last).ravel(),
                output.ravel(),
            ]
        )
    return np.array(features)


def rally_features(times, xy):
    # The caller slices at the issuance timestamp before any resampling. The regular
    # grid estimates movement between earlier marks, including changes of direction.
    grid = np.linspace(-5, 0, 26)
    sampled = np.stack([np.interp(grid, times, xy[:, k]) for k in (0, 1)], axis=1)
    turns = []
    for axis in (0, 1):
        velocity = np.diff(sampled[:, axis])
        ids = np.flatnonzero(abs(velocity) > 0.012)
        edges = ids[1:][velocity[ids[1:]] * velocity[ids[:-1]] < 0]
        last = edges[-1] if len(edges) else 0
        turns.extend([len(edges), -grid[last], *sampled[last]])
    # A repeating exchange can have a period around 2–4 seconds. Compare the recent
    # half-second with earlier segments. Never follow a segment beyond the cutoff.
    lags = np.arange(5, 22)
    distances = [np.linalg.norm(sampled[-4:] - sampled[-4 - lag : -lag]) for lag in lags]
    closest = lags[np.argmin(distances)]
    return np.r_[
        -times[0],
        np.mean(xy, 0),
        np.min(xy, 0),
        np.max(xy, 0),
        np.std(xy, 0),
        turns,
        sampled[::2].ravel(),
        closest * 0.2,
        min(distances),
        sampled[-closest:][:: max(1, closest // 3)][:3].ravel(),
    ]


def context(work, splits):
    release = RacketVisionRelease.open()
    spec = RacketVisionSpec(
        **yaml.safe_load(Path("configs/m2_racketvision_long_v2.yaml").read_text())["window"]
    )
    study = load_racketvision(spec, splits=tuple(splits))
    for split, rows in study.windows.items():
        clips = {}
        extra = []
        for clip_id, cutoff in zip(rows["clip_id"], rows["t0"], strict=True):
            if clip_id not in clips:
                clips[clip_id] = release.clip(*clip_id.rsplit("_", 1))
            clip = clips[clip_id]
            times = clip.times_s[clip.label_frames]
            start = max(-5 + cutoff, max((t for t in clip.cuts_s if t <= cutoff), default=0))
            take = (times >= start) & (times <= cutoff) & np.isfinite(clip.label_xy).all(axis=1)
            extra.append(rally_features(times[take] - cutoff, clip.label_xy[take] / SIZE))
        np.save(work / split / "context.npy", extra)


def source(work, split):
    f = work / split
    rows = np.fromfile(f / "input.f32", dtype="f4").reshape(-1, 8, 4)
    native = np.fromfile(f / "native.f32", dtype="f4").reshape(-1, 7, 2)
    features = design(rows, native)
    if (f / "context.npy").exists():
        features = np.c_[features, np.load(f / "context.npy")]
    with np.load(f / "labels.npz") as data:
        return (
            features,
            native[:, 4:] * SIZE,
            data["y"][:, 4:],
            data["mask"][:, 4:],
            data["group"],
        )


def robust_fit(x, y, penalty):
    mat = np.column_stack((np.ones(len(x)), x))
    regularizer = np.eye(mat.shape[1]) * penalty
    regularizer[0, 0] = 1e-6
    w = np.ones(len(x))
    for _ in range(12):
        coef = np.linalg.solve((mat.T * w) @ mat + regularizer, (mat.T * w) @ y)
        error = np.linalg.norm(mat @ coef - y, axis=1)
        w = np.minimum(4, 140 / np.maximum(error, 20))
    return coef


def train(x, base, truth, mask, kind):
    rng = np.random.default_rng(67)
    center = np.median(x, axis=0)
    scale = np.maximum((np.quantile(x, 0.85, axis=0) - np.quantile(x, 0.15, axis=0)) / 2, 0.02)
    z = np.clip((x - center) / scale, -5, 5)
    state = {"center": center, "scale": scale, "kind": kind, "models": []}
    if kind == "random_basis":
        # A fixed hidden layer permits robust regularized training without fitting each camera.
        w = rng.normal(0, 1 / np.sqrt(z.shape[1]), size=(z.shape[1], 96))
        b = rng.normal(0, 0.6, size=96)
        z = np.c_[z, np.tanh(z @ w + b)]
        state.update(w=w, b=b)
    for h in range(3):
        ids = mask[:, h]
        residual = truth[ids, h] - base[ids, h]
        if kind in ("ridge", "random_basis"):
            model = robust_fit(z[ids], residual, 80 if kind == "ridge" else 150)
        elif kind == "forest":
            model = ExtraTreesRegressor(
                n_estimators=110,
                max_depth=12,
                min_samples_leaf=15,
                max_features=0.6,
                random_state=67,
                n_jobs=4,
            ).fit(z[ids], residual)
        elif kind == "trees":
            model = [
                HistGradientBoostingRegressor(
                    loss="absolute_error",
                    max_iter=100,
                    max_leaf_nodes=9,
                    learning_rate=0.065,
                    min_samples_leaf=90,
                    l2_regularization=3,
                    early_stopping=False,
                    random_state=67,
                ).fit(z[ids], residual[:, i])
                for i in (0, 1)
            ]
        else:
            model = (z[ids], residual)
        state["models"].append(model)
    return state


def residuals(state, x):
    z = np.clip((x - state["center"]) / state["scale"], -5, 5)
    kind = state["kind"]
    if kind == "random_basis":
        z = np.c_[z, np.tanh(z @ state["w"] + state["b"])]
    corrections = []
    for model in state["models"]:
        if kind in ("ridge", "random_basis"):
            correction = np.column_stack((np.ones(len(z)), z)) @ model
        elif kind == "forest":
            correction = model.predict(z)
        elif kind == "trees":
            correction = np.stack([m.predict(z) for m in model], axis=-1)
        else:
            train, residual = model
            correction = []
            for chunk in np.array_split(z, max(1, len(z) // 256)):
                d = cdist(chunk, train, metric="sqeuclidean")
                neighbors = np.argpartition(d, 64, axis=1)[:, :64]
                samples = residual[neighbors]
                w = 1 / (1 + np.take_along_axis(d, neighbors, axis=1))
                m = np.average(
                    samples, axis=1, weights=np.broadcast_to(w[:, :, None], samples.shape)
                )
                for _ in range(8):
                    weights = w / np.maximum(np.linalg.norm(samples - m[:, None, :], axis=-1), 5)
                    m = np.average(
                        samples, axis=1, weights=np.broadcast_to(weights[:, :, None], samples.shape)
                    )
                correction.extend(m)
            correction = np.array(correction)
        corrections.append(correction)
    return np.stack(corrections, axis=1)


def correction(state, x, base):
    estimate = residuals(state, x)
    return estimate - base if state.get("direct", False) else estimate


def select(work):
    x, base, y, mask, groups = source(work, "train")
    xv, bv, yv, mv, gv = source(work, "val")
    if set(groups) & set(gv):
        raise ValueError("Training and validation groups overlap")
    old = score(bv, yv, mv)
    trials = []
    longer = (work / "train/context.npy").exists()
    kinds = (
        ("random_basis", "trees", "forest")
        if longer
        else ("ridge", "random_basis", "trees", "neighbors")
    )
    family = []
    for kind in kinds:
        for direct in (False, True) if longer else (False,):
            model = train(x, np.zeros_like(base) if direct else base, y, mask, kind)
            model["direct"] = direct
            name = kind + ("-absolute" if direct else "")
            joblib.dump(model, work / (name + ".joblib"))
            family.append((name, correction(model, xv, bv)))
    if longer:
        members = [name for name, _ in family]
        joblib.dump(
            [joblib.load(work / (name + ".joblib")) for name in members], work / "ensemble.joblib"
        )
        family.append(("ensemble", np.mean([d for _, d in family], axis=0)))
    for name, delta in family:
        for w in WEIGHTS:
            errors = score(bv + w * delta, yv, mv)
            trials.append(
                {"name": name, "weight": w, "errors": errors.tolist(), "mean": float(errors.mean())}
            )
    best = min(trials, key=lambda r: r["mean"])
    new = np.array(best["errors"])
    accepted = passes_gate(old, new)
    path = work / (best["name"] + ".joblib")
    report = {
        "horizons": [3, 4, 5],
        "train_groups": len(set(groups)),
        "validation_groups": len(set(gv)),
        "validation_targets": mv.sum(0).tolist(),
        "incumbent": old.tolist(),
        "trials": trials,
        "selected": best,
        "accepted": accepted,
        "selected_model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    save(work / "selection.json", report)
    print("Validation", old, best, accepted, flush=True)


def evaluate(work):
    r = json.loads((work / "selection.json").read_text())
    if not r["accepted"]:
        raise ValueError("Candidate did not pass the validation gate")
    choice = r["selected"]
    f = work / (choice["name"] + ".joblib")
    if hashlib.sha256(f.read_bytes()).hexdigest() != r["selected_model_sha256"]:
        raise ValueError("Selected weights changed after validation")
    x, b, y, m, g = source(work, "test")
    for split in ("train", "val"):
        with np.load(work / split / "labels.npz") as prior:
            if set(g) & set(prior["group"]):
                raise ValueError("Test groups overlap model development")
    models = joblib.load(f)
    if not isinstance(models, list):
        models = [models]
    yhat = b + choice["weight"] * np.mean([correction(model, x, b) for model in models], axis=0)
    old = score(b, y, m)
    new = score(yhat, y, m)
    groups = sorted(set(g))
    improvement = np.linalg.norm(yhat - y, axis=-1) - np.linalg.norm(b - y, axis=-1)
    sums = np.array([[improvement[(g == s) & m[:, i], i].sum() for i in range(3)] for s in groups])
    counts = np.array([m[g == s].sum(0) for s in groups])
    rng = np.random.default_rng(95)
    draw = rng.integers(0, len(groups), size=(10000, len(groups)))
    deltas = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    intervals = np.percentile(deltas, [2.5, 97.5], axis=0).T
    report = {
        "test_groups": len(groups),
        "tested_targets": m.sum(0).tolist(),
        "incumbent": old.tolist(),
        "challenger": new.tolist(),
        "mean_gain_pct": float((1 - new.mean() / old.mean()) * 100),
        "clustered_intervals_delta_px": intervals.tolist(),
        "equal_lead_clustered_interval_delta_px": np.percentile(
            deltas.mean(axis=1), [2.5, 97.5]
        ).tolist(),
        "promoted": passes_gate(old, new),
    }
    save(work / "test.json", report)
    print("Test", report, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["prepare", "context", "select", "prepare-test", "test"])
    p.add_argument("--work", type=Path, default=Path("outputs/ball-tail-calibration"))
    p.add_argument(
        "--resources", type=Path, default=Path("build/Local/RogerNet.app/Contents/Resources")
    )
    a = p.parse_args()
    if a.step == "prepare":
        inputs(a.work, ("train", "val"), a.resources)
    elif a.step == "context":
        context(a.work, ("train", "val"))
    elif a.step == "select":
        select(a.work)
    elif a.step == "prepare-test":
        if not json.loads((a.work / "selection.json").read_text())["accepted"]:
            raise ValueError("Validation gate failed")
        inputs(a.work, ("test",), a.resources)
        if (a.work / "train/context.npy").exists():
            context(a.work, ("test",))
    else:
        evaluate(a.work)


if __name__ == "__main__":
    main()
