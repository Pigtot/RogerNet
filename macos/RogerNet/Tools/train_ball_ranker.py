# Fit an on-device ball-candidate ranker on the official, match-disjoint RacketVision training data.
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from rogernet.config import project_root
from rogernet.data.racketvision import RacketVisionRelease

ROOT = project_root()
WORK = ROOT / "outputs/ball-ranker"
WIDTH = 169  # frame, PTS, normalized xy, and 165 measured features
DEV = ("FZVowjaH2Aw", "vqEQEFixXog")
THRESHOLD_PX = np.hypot(1920, 1080) * 0.01


def matches(split):
    if split == "development":
        for name in DEV:
            movie = ROOT / "outputs/Match Library" / (name + ".mp4")
            track = json.loads(movie.with_suffix(".roger.json").read_text())
            fps = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=avg_frame_rate",
                    "-of",
                    "csv=p=0",
                    movie,
                ],
                text=True,
            ).split("/")
            fps = int(fps[0]) / int(fps[1])
            rows = {round(m["t"] * fps): [m.get("x"), m.get("y")] for m in track["observations"]}
            yield name, movie, rows
    else:
        release = RacketVisionRelease.open()
        for match, rally in release.groups[split]:
            name = match + "_" + rally
            movie = release.root / "videos" / (name + ".mp4")
            csv_file = release.root / "all" / match / "csv" / (rally + "_ball.csv")
            with csv_file.open() as f:
                rows = {
                    int(r["Frame"]): [int(r["X"]) / 1920, int(r["Y"]) / 1080]
                    if r["Visibility"] == "1"
                    else [None, None]
                    for r in csv.DictReader(f)
                }
            yield name, movie, rows


def extract(args):
    out = WORK / "data" / args.split
    out.mkdir(parents=True, exist_ok=True)
    pairs = list(matches(args.split))
    if args.limit:
        pairs = pairs[: args.limit]
    jobs = [
        {
            "movie": m.resolve().as_uri(),
            "destination": (out / (name + ".bin")).resolve().as_uri(),
            "indices": sorted(ref) if not args.all_frames else None,
        }
        for name, m, ref in pairs
    ]

    def run(shard):
        manifest = out / f"jobs-{shard}.json"
        manifest.write_text(json.dumps(jobs[shard :: args.workers]))
        subprocess.run([args.exporter, manifest], check=True)

    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        list(workers.map(run, range(args.workers)))


def batches(split):
    for name, _, ref in matches(split):
        path = WORK / "data" / split / (name + ".bin")
        if not path.exists():
            continue
        raw = np.fromfile(path, dtype=np.float32).reshape(-1, WIDTH)
        frame = raw[:, 0].astype(np.int32)
        for index, target in ref.items():
            if target[0] is None:
                continue
            lo, hi = frame.searchsorted([index, index + 1])
            points = raw[lo:hi]
            distance = np.linalg.norm((points[:, 2:4] - target) * [1920, 1080], axis=1)
            yield name, index, points, distance


def report(split, model):
    total = ceiling = returned = hits = 0
    results = []
    for name, index, points, distance in batches(split):
        total += 1
        if len(points) == 0:
            continue
        ceiling += int(distance.min() <= THRESHOLD_PX)
        scores = model.decision_function(points[:, 4:]) if model is not None else points[:, 10]
        best = np.argmax(scores)
        returned += 1
        hits += int(distance[best] <= THRESHOLD_PX)
        for rank, i in enumerate(np.argsort(scores)[-12:][::-1], start=1):
            results.append((name, index, rank, points[i, 2], points[i, 3], scores[i], distance[i]))
    out = {
        "visible": total,
        "oracle_hits": ceiling,
        "returned": returned,
        "top1_correct": hits,
        "top1_hit_rate": hits / max(1, total),
    }
    print(split, out, flush=True)
    return out, results


def export_ensemble(model):
    return {
        "features": int(model.n_features_in_),
        "initial": float(model._baseline_prediction.ravel()[0]),
        "trees": [
            [
                [
                    int(z["feature_idx"]),
                    float(z["num_threshold"]),
                    int(z["left"]),
                    int(z["right"]),
                    float(z["value"]),
                    bool(z["is_leaf"]),
                ]
                for z in predictor[0].nodes
            ]
            for predictor in model._predictors
        ],
    }


def fit(folder: Path, adaptation: str | None, teacher_path: Path | None, coarse_only: bool):
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier

    rng = np.random.default_rng(20261202)
    X, y, weights, used = [], [], [], set()
    teacher = joblib.load(teacher_path) if teacher_path else None
    for split in ("train", "development") if adaptation else ("train",):
        for name, _, rows, dist in batches(split):
            if split == "development" and adaptation not in ("both", name):
                continue
            used.add(name)
            pos = np.flatnonzero(dist < 9)
            neg = np.flatnonzero(dist > 25)
            # Include hard negatives from every proposal family. Frame pairs always stay
            # in a single match split, including during local camera-domain adaptation.
            if len(neg) > 36:
                hard = []
                for group in range(4):
                    pool = neg[rows[neg, 4 + 63] == group]
                    hard.extend(pool[:4])
                if teacher is not None:
                    pool = rng.choice(neg, min(len(neg), 96), replace=False)
                    hard.extend(pool[np.argsort(teacher.decision_function(rows[pool, 4:]))[-8:]])
                neg = np.unique(
                    np.r_[np.asarray(hard, dtype=int), rng.choice(neg, 20, replace=False)]
                )
            ids = np.r_[pos, neg]
            if not len(ids):
                continue
            local_weight = 12 if split == "development" else 1
            X.append(rows[ids, 4:].copy())
            y.append(dist[ids] < 9)
            weights.append(
                local_weight
                * np.r_[np.full(len(pos), 1 / max(1, len(pos))), np.full(len(neg), 0.12)]
            )
    expected = {name for name, _, _ in matches("train")}
    if adaptation:
        expected.update(DEV if adaptation == "both" else [adaptation])
    if missing := expected - used:
        raise ValueError(f"Missing labeled training matches: {sorted(missing)}")
    X = np.concatenate(X)
    y = np.concatenate(y)
    weights = np.concatenate(weights)
    # Lighting and camera white balance can make a yellow ball blue-white on video.
    # Attenuate or shift chroma without changing the center, motion or frame labels.
    idx = rng.choice(len(X), len(X) // 2, replace=False)
    alt = X[idx].copy()
    saturation = rng.uniform(0.10, 0.95, size=(len(alt), 1)).astype(np.float32)
    alt[:, 3:5] = 128 + (alt[:, 3:5] - 128) * saturation + rng.uniform(-15, 15, size=(len(alt), 2))
    colors = [7 + 8 * i + j for i in range(7) for j in (6, 7)]
    colors += [65 + 4 * i + j for i in range(25) for j in (1, 2)]
    alt[:, colors] *= saturation
    alt[:, 2] += rng.uniform(-15, 15, size=len(alt))
    X = np.concatenate((X, alt))
    y = np.r_[y, y[idx]]
    weights = np.r_[weights, weights[idx] * 0.75]
    print("Training", X.shape, int(y.sum()), "positives across", len(used), "matches", flush=True)
    model = HistGradientBoostingClassifier(
        max_iter=160,
        max_leaf_nodes=23,
        min_samples_leaf=30,
        learning_rate=0.12,
        l2_regularization=1.2,
        early_stopping=False,
        random_state=42,
    )
    if coarse_only:
        model = joblib.load(folder / "ranker.joblib")
    else:
        model.fit(X, y, sample_weight=weights)
        joblib.dump(model, folder / "ranker.joblib")
    # Rank with a small fixed patch before spending time on multiscale rings.
    # The order agrees with BallImage.compactFeatures on the native app.
    patch_sites = (2, 10, 14, 22, 0, 4, 20, 24)
    compact = [0, 1, 2, 3, 4, 5, 6, 63, 64]
    compact.extend(65 + 4 * site + k for site in patch_sites for k in range(4))
    coarse = HistGradientBoostingClassifier(
        max_iter=38,
        max_leaf_nodes=11,
        min_samples_leaf=30,
        learning_rate=0.15,
        early_stopping=False,
        random_state=42,
    ).fit(X[:, compact], y, sample_weight=weights)
    payload = export_ensemble(model)
    payload["compact"] = export_ensemble(coarse)
    joblib.dump(coarse, folder / "compact.joblib")
    (folder / "BallRanker.json").write_text(json.dumps(payload, separators=(",", ":")))
    (folder / "training.json").write_text(
        json.dumps(
            {
                "matches": sorted(used),
                "positive": int(y.sum()),
                "examples": len(y),
                "features": WIDTH - 4,
                "development_adaptation": adaptation,
                "seed": 20261202,
                "compact_indices": compact,
            },
            indent=2,
        )
    )


def main():
    global WORK
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["extract", "fit", "oracle", "score"])
    p.add_argument("--split", default="train", choices=["train", "val", "test", "development"])
    p.add_argument("--exporter", type=Path, default=Path("/private/tmp/rogernet-ranker-proposals"))
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--limit", type=int)
    p.add_argument("--all-frames", action="store_true")
    p.add_argument("--work", type=Path, default=WORK)
    p.add_argument("--variant", default="official")
    p.add_argument("--adapt", choices=["both", *DEV])
    p.add_argument("--teacher", type=Path)
    p.add_argument(
        "--coarse-only",
        action="store_true",
        help="Reuse an existing full ranker during cascade development.",
    )
    a = p.parse_args()
    WORK = a.work.resolve()
    folder = WORK / a.variant
    folder.mkdir(parents=True, exist_ok=True)
    if a.mode == "extract":
        extract(a)
    elif a.mode == "fit":
        fit(folder, a.adapt, a.teacher, a.coarse_only)
    else:
        import joblib

        m = joblib.load(folder / "ranker.joblib") if a.mode == "score" else None
        result, rows = report(a.split, m)
        (folder / f"{a.mode}-{a.split}.json").write_text(json.dumps(result, indent=2))
        if m is not None:
            with (folder / f"predictions-{a.split}.csv").open("w") as f:
                w = csv.writer(f)
                w.writerow(["clip", "frame", "rank", "x", "y", "logit", "miss_px"])
                w.writerows(rows)


if __name__ == "__main__":
    main()
