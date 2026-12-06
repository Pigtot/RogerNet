# Fine-tune the public half-second model's output layer on a single CPU thread.
import argparse
import copy
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from rogernet.acquisition.inventory import sha256_file
from rogernet.config import load_yaml, project_root
from rogernet.data.racketvision import RacketVisionSpec, load_racketvision
from rogernet.experiments.half_second import forecast_inputs
from rogernet.models.features import Normalizer
from rogernet.models.transformer import TransformerForecaster


def run(out: Path):
    root = project_root()
    source = root / "runs/half_ablation/features/no_racket"
    record = json.loads((source / "result.json").read_text())
    checkpoint = source / "checkpoints/transformer.pt"
    release = root / "outputs/native-model/ball-only-release"
    norm = Normalizer(**json.loads((source / "normalizer.json").read_text()))
    weights = Path("HalfSecondForecast.mlpackage/Data/com.apple.CoreML/weights/weight.bin")
    baseline_hash = sha256_file(checkpoint)
    export = json.loads((release / "half_second_metrics.json").read_text())
    if not (
        record["sha256"] == baseline_hash == export["checkpoint_sha256"]
        and sha256_file(release / weights) == sha256_file(root / "macos/RogerNet/Models" / weights)
    ):
        raise ValueError("Could not trace the training checkpoint to the public model.")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    net = TransformerForecaster(1, **record["model_kwargs"]).eval()
    net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    original = copy.deepcopy(net.head)
    scale = torch.tensor(norm.target_scale, dtype=torch.float32)
    window = RacketVisionSpec(
        **load_yaml("configs/m2_racketvision_long.yaml")["window"], include_racket=True
    )
    h = window.horizons_s.index(0.5)
    out.mkdir(parents=True, exist_ok=False)

    def save(name, obj):
        (out / name).write_text(json.dumps(obj, indent=2) + "\n")

    save(
        "protocol.json",
        {
            "base_sha256": baseline_hash,
            "revision": record["revision"],
            "seed": 42,
            "layers_updated": ["head.weight", "head.bias"],
            "cpu_threads": 1,
            "epochs": 8,
            "optimizer": "Adam",
            "lr": 0.00025,
            "batch_size": 256,
            "loss": "mean Euclidean miss in pixels",
            "selection": "lowest validation mean miss, baseline eligible, first tie",
            "prefix_s": window.prefix_s,
            "horizon_s": 0.5,
            "test_access": "only after selection is written",
        },
    )

    def features(split):
        data = load_racketvision(window, splits=(split,))
        if data.provenance["revision"] != record["revision"]:
            raise ValueError("Unexpected data revision.")
        raw = data.windows[split]
        valid = raw["future_mask"][:, h]
        inp = forecast_inputs(raw, norm)
        inp["x"][..., norm.ball_features : -3] = 0  # Live playback has no racket annotations.
        with torch.no_grad():
            z = torch.cat(
                [
                    net.encode(x, m)
                    for x, m in zip(
                        inp["x"][valid].split(256), inp["mask"][valid].split(256), strict=True
                    )
                ]
            )
        delta_px = (
            torch.tensor(raw["future_true"][valid, h], dtype=torch.float32) - inp["anchor"][valid]
        )
        return z, delta_px, raw["match_id"][valid].astype(str)

    train, y, train_matches = features("train")
    val, vy, val_matches = features("val")
    if set(train_matches) & set(val_matches):
        raise ValueError("Overlapping train and validation matches.")

    def misses(head, x, target):
        return torch.linalg.vector_norm(head(x) * scale - target, dim=-1)

    with torch.no_grad():
        initial = float(misses(original, val, vy).mean())
    if abs(initial - record["mean_miss_px"]) > 0.01:
        raise ValueError("Baseline differs from the previously measured shipping candidate.")
    best, epoch, state = initial, 0, copy.deepcopy(original.state_dict())
    opt = torch.optim.Adam(net.head.parameters(), lr=0.00025)
    history = [{"epoch": 0, "validation_px": initial}]
    for i in range(1, 9):
        for ix in torch.randperm(len(y)).split(256):
            opt.zero_grad()
            loss = misses(net.head, train[ix], y[ix]).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            score = float(misses(net.head, val, vy).mean())
        history.append({"epoch": i, "validation_px": score})
        if score < best:
            best, epoch, state = score, i, copy.deepcopy(net.head.state_dict())
    net.head.load_state_dict(state)
    torch.save(net.state_dict(), out / "candidate.pt")
    shutil.copyfile(source / "normalizer.json", out / "normalizer.json")
    save(
        "selection.json",
        {
            "epoch": epoch,
            "history": history,
            "checkpoint_sha256": sha256_file(out / "candidate.pt"),
        },
    )
    test, ty, test_matches = features("test")
    if set(test_matches) & (set(train_matches) | set(val_matches)):
        raise ValueError("Overlapping test matches.")
    results = {}
    for split, x, targets, matches in (
        ("val", val, vy, val_matches),
        ("test", test, ty, test_matches),
    ):
        with torch.no_grad():
            old = misses(original, x, targets).numpy()
            new = misses(net.head, x, targets).numpy()
        ids = np.unique(matches)
        by_match = {
            m: {
                "n": int((matches == m).sum()),
                "base_px": float(old[matches == m].mean()),
                "tuned_px": float(new[matches == m].mean()),
            }
            for m in ids
        }
        changes = np.array([(new[matches == m] - old[matches == m]).sum() for m in ids])
        counts = np.array([by_match[m]["n"] for m in ids])
        draws = np.random.default_rng(42).integers(0, len(ids), size=(5000, len(ids)))
        interval = np.quantile(
            changes[draws].sum(axis=1) / counts[draws].sum(axis=1), [0.025, 0.975]
        )
        np.savez_compressed(
            out / f"{split}-misses.npz", match=matches, baseline_px=old, tuned_px=new
        )
        results[split] = {
            "n": len(x),
            "matches": len(ids),
            "base_px": float(old.mean()),
            "tuned_px": float(new.mean()),
            "paired_change_95pct_px": interval.tolist(),
            "per_match": by_match,
        }
    save(
        "results.json",
        {
            "train_windows": len(train),
            "train_matches": len(set(train_matches)),
            "epoch": epoch,
            **results,
        },
    )
    print(
        json.dumps(
            {k: {a: v for a, v in b.items() if a != "per_match"} for k, b in results.items()},
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path, help="New local experiment folder")
    run(parser.parse_args().output)
