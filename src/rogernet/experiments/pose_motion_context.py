# Fit image-space foot placement from movement, court position and their interactions at three seconds.
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from rogernet.experiments.pose_placement import install

# The Swift pose model constructs these same 19 base features and eight interaction blocks.
CONTEXT_AXES = [1, 2, 4, 5, 6, 10, 16, 18]
REFLECTION = np.array([1, -1, 1, -1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1])


def qualifies(score, improvement):
    """Gate on the same joints, and separately retain coverage against the previous model."""
    previous, model = score["previousScreen"], score["model"]
    # The scorer accumulates both distances on exactly the same joints.
    better = model <= previous * (1 - improvement) if improvement > 0 else model < previous
    return (
        score["joints"] > 0
        and previous > 0
        and better
        and score["issued"] >= 0.98 * score["priorIssued"]
        and score["joints"] >= 0.98 * score["priorJoints"]
        and score["hits15"] >= score["priorHits15"] - 0.005 * score["joints"]
    )


def fit(training, examples, near):
    from sklearn.linear_model import Ridge

    rows = [
        row
        for name in training
        for row in examples[name]
        if row["horizon"] == 3 and row["near"] == near
    ]
    raw = np.array([r["features"] for r in rows])
    displacement = np.array([[r["target"][k] - r["base"][k] for k in ("x", "y")] for r in rows])
    x = np.vstack([raw, raw * REFLECTION])
    y = np.vstack([displacement, displacement * [-1, 1]])
    scale = np.maximum(x.std(axis=0), 0.015)
    scale[0] = 1
    linear = x / scale
    terms = np.column_stack(
        [linear] + [linear[:, 1:] * np.clip(linear[:, [j]], -2, 2) for j in CONTEXT_AXES]
    )
    # Downweight large misses so a few identity swaps cannot dictate every player's recovery.
    influence = np.ones(len(x))
    for _ in range(5):
        model = Ridge(alpha=0.015 * len(x), fit_intercept=False).fit(
            terms, y, sample_weight=influence
        )
        error = np.linalg.norm((model.predict(terms) - y) * [1920, 1080], axis=1)
        influence = 1 / np.maximum(1, error / 100)
    return {"scale": scale.tolist(), "weights": model.coef_.tolist()}


def plan(folder, source):
    existing = json.loads((folder.parent / "split.json").read_text())
    second = json.loads((folder.parent / "placement-split.json").read_text())

    def ordered(split):
        pairs = json.loads((source / "info" / f"{split}.json").read_text())
        names = [
            "_".join(pair)
            for pair in pairs
            if (source / "videos" / ("_".join(pair) + ".mp4")).is_file()
        ]
        return sorted(
            names,
            key=lambda name: hashlib.sha256(
                ("rogernet-placement-expanded:" + name).encode()
            ).digest(),
        )

    train = existing["train"] + [n for n in ordered("train") if n not in existing["train"]][:96]
    val = existing["val"]
    fresh = [n for n in ordered("test") if n not in set(existing["test"] + second["test"])]
    fresh += [n for n in ordered("val") if n not in val][:18]
    other_groups = {n.split("_")[0] for n in train + val + existing["test"] + second["test"]}
    assert not other_groups.intersection(n.split("_")[0] for n in fresh)
    for name, entries in (
        ("training", train),
        ("validation", val),
        ("development", train + val),
        ("fresh", fresh),
    ):
        (folder / f"{name}.json").write_text(json.dumps(entries, indent=2))
    for name, entries in (("val-score-list", val), ("fresh-score-list", fresh)):
        (folder / f"{name}.json").write_text(json.dumps({"test": entries}, indent=2))


def main():
    parser = argparse.ArgumentParser(
        description="Train and export three-second player placement on the selected training IDs."
    )
    parser.add_argument("command", choices=("plan", "fit", "select"))
    parser.add_argument(
        "--folder", type=Path, default=Path("outputs/pose-transformer/expanded-placement")
    )
    parser.add_argument("--root", type=Path, default=Path("data/raw/racketvision/tennis"))
    parser.add_argument("--previous", type=Path, default=Path("outputs/native-model/live-pose"))
    parser.add_argument(
        "--selected", type=Path, default=Path("outputs/native-model/pose-motion-context-selected")
    )
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    if args.command == "plan":
        plan(args.folder, args.root)
        return
    if args.command == "select":
        validation, fresh = [
            json.loads((args.folder / f"{name}-native.json").read_text())
            for name in ("val", "fresh")
        ]
        candidate = json.loads((args.folder / "candidate/placement.json").read_text())
        selected = []
        for side in ("near", "far"):
            if qualifies(validation[side]["3.0"], 0.03) and qualifies(fresh[side]["3.0"], 0):
                selected.append(side + "30")
        candidate["interactions"] = {
            k: v for k, v in candidate["interactions"].items() if k in selected
        }
        args.selected.mkdir(exist_ok=True, parents=True)
        (args.selected / "placement.json").write_text(json.dumps(candidate, indent=2) + "\n")
        install(args.previous / "PlayerPoseForecast.mlpackage", args.selected, candidate)
        print("Adopted three-second placement:", selected)
        return
    names = json.loads((args.folder / "training.json").read_text())
    data = json.loads((args.folder / "native-development.json").read_text())
    metadata = json.loads((args.previous / "placement.json").read_text())
    metadata["interactions"] = {k + "30": fit(names, data, k == "near") for k in ("near", "far")}
    candidate = args.folder / "candidate"
    candidate.mkdir(exist_ok=True)
    (candidate / "placement.json").write_text(json.dumps(metadata, indent=2) + "\n")
    install(args.previous / "PlayerPoseForecast.mlpackage", candidate, metadata)


if __name__ == "__main__":
    main()
