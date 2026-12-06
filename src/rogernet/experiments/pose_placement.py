# Fit a small regularized per-side foot-location correction and install only validation-selected horizons.
import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def fit(path, split_path):
    data, splits = (json.loads(p.read_text()) for p in (path, split_path))
    assert set(data) == set(splits["train"] + splits["val"])
    result = {}
    for near in (True, False):
        for horizon in (0.5, 1.0, 3.0):
            rows = [
                r
                for name in splits["train"]
                for r in data[name]
                if r["near"] == near and r["horizon"] == horizon
            ]
            x = np.array([r["features"] for r in rows])
            delta = np.array([[r["target"][c] - r["base"][c] for c in ("x", "y")] for r in rows])
            # A left/right reflection leaves longitudinal coordinates unchanged. This symmetric fit
            # prevents a small group of matches teaching the model to favour one sideline.
            reflect = np.array([1, -1, 1, -1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1])
            x = np.vstack((x, x * reflect))
            delta = np.vstack((delta, delta * [-1, 1]))
            scale = np.maximum(x.std(axis=0), 0.015)
            scale[0] = 1
            xn = x / scale
            row_weight = np.ones(len(x))
            for _ in range(4):
                ridge = np.eye(x.shape[1]) * 0.02 * len(x)
                w = np.linalg.solve(
                    xn.T @ (row_weight[:, None] * xn) + ridge, xn.T @ (row_weight[:, None] * delta)
                )
                error_px = np.linalg.norm((xn @ w - delta) * [1920, 1080], axis=1)
                row_weight = 1 / np.maximum(1, error_px / 120)
            key = ("near" if near else "far") + str(int(horizon * 10))
            result[key] = (w / scale[:, None]).T.tolist()
    return {"weights": result}


def install(source, output, correction):
    import coremltools as ct

    output.mkdir(parents=True, exist_ok=True)
    target = output / "PlayerPoseForecast.mlpackage"
    model = ct.models.MLModel(str(source), compute_units=ct.ComputeUnit.CPU_ONLY)
    model.user_defined_metadata["foot_placement_v1"] = json.dumps(
        correction, separators=(",", ":"), allow_nan=False
    )
    model.save(str(target))
    ready = ct.models.MLModel(str(target), compute_units=ct.ComputeUnit.CPU_ONLY)
    shutil.copytree(
        ready.get_compiled_model_path(), output / "PlayerPoseForecast.mlmodelc", dirs_exist_ok=True
    )


def select(original, candidate, correction):
    old, new = [json.loads(p.read_text()) for p in (original, candidate)]
    approved = []
    summary = []
    for side, items in old.items():
        for horizon, baseline in items.items():
            model = new[side][horizon]

            def mean(row, field):
                return row[field] / row["joints"]

            # Gate each side and horizon on held-out validation screen error against BOTH original placement
            # and the fully stationary pose. Keep the verified shape weights for every output.
            passed = (
                mean(model, "model") <= 0.97 * mean(baseline, "model")
                and mean(model, "model") < mean(model, "frozen")
                and model["issued"] >= baseline["issued"] * 0.98
                and model["joints"] >= baseline["joints"] * 0.98
            )
            key = side + str(int(float(horizon) * 10))
            if passed:
                approved.append(key)
            summary.append(
                {
                    "side": side,
                    "horizon_s": float(horizon),
                    "before_px": mean(baseline, "model"),
                    "after_px": mean(model, "model"),
                    "stay_px": mean(model, "frozen"),
                    "promote": passed,
                }
            )
    return ({"weights": {k: w for k, w in correction["weights"].items() if k in approved}}, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "fit", "select"])
    parser.add_argument("--data", type=Path, default=Path("outputs/pose-transformer"))
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("outputs/native-model/live-pose/PlayerPoseForecast.mlpackage"),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--root", type=Path, default=Path("data/raw/racketvision/tennis"))
    args = parser.parse_args()
    if args.command == "plan":
        from rogernet.data.player_poses import plan

        original = plan(args.root)
        reserved = plan(args.root, test_offset=len(original["test"]))
        assert not set(original["test"]) & set(reserved["test"])
        files = {
            "placement-split": reserved,
            "placement-test-movies": reserved["test"],
            "placement-development-movies": reserved["train"] + reserved["val"],
            "pose-val-split": {"test": reserved["val"]},
        }
        for stem, data in files.items():
            (args.data / (stem + ".json")).write_text(json.dumps(data, indent=2) + "\n")
        return
    if args.output is None:
        parser.error("--output is required when fitting or selecting")
    args.output.mkdir(parents=True, exist_ok=True)
    weights = fit(args.data / "placement-development.json", args.data / "placement-split.json")
    if args.command == "select":
        weights, table = select(
            args.data / "val-original.json", args.data / "val-candidate.json", weights
        )
        (args.output / "validation.json").write_text(json.dumps(table, indent=2) + "\n")
    (args.output / "placement.json").write_text(json.dumps(weights, indent=2) + "\n")
    install(args.source, args.output, weights)


if __name__ == "__main__":
    main()
