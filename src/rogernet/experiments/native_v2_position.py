# Test one causal image-position extension of the ordered-motion transformer on long leads.
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from rogernet import envrecord
from rogernet.data.racketvision import RacketVisionSpec, load_racketvision
from rogernet.evaluation.metrics import cluster_bootstrap_mean
from rogernet.experiments.racketvision_protocol import windows_with_targets
from rogernet.experiments.native_export import HORIZONS, NativeForecast, write_native_model
from rogernet.experiments.native_v2 import ShortAndLong, means, positions, restore
from rogernet.models.features import Normalizer, to_tensors
from rogernet.models.transformer import TransformerForecaster
from rogernet.training.train import TrainConfig, train_model


class PositionTail(nn.Module):
    def __init__(self, previous, position, start):
        super().__init__()
        self.previous, self.position, self.start = previous, position, start

    def forward(self, observations):
        return torch.cat(
            (
                self.previous(observations)[:, : self.start],
                self.position(observations)[:, self.start :],
            ),
            dim=1,
        )


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def run(shipped_run, short_run, output, resume=None):
    cfg = yaml.safe_load(Path("configs/m2_racketvision_long_v2.yaml").read_text())
    spec = RacketVisionSpec(**cfg["window"])
    studies = load_racketvision(spec, splits=("train", "val"))
    if cfg["seed"] != 0:
        raise ValueError("The matched long-horizon study uses fixed seed zero.")
    for source in (shipped_run, short_run):
        splits = json.loads((source / "splits.json").read_text())
        if any(splits[name] != ids for name, ids in studies.splits.items()):
            raise ValueError(f"Data split differs from {source}")
    if resume is None:
        run_dir = Path("runs/m2_racketvision_long_v2_position") / datetime.now().strftime(
            "%Y%m%d-%H%M%S-%f_seed0"
        )
        run_dir.mkdir(parents=True)
        cfg["image_position"] = "observed"
        cfg["train"]["device"] = "cpu"
        cfg["experiment"] = "m2_racketvision_long_v2_position"
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        save(run_dir / "splits.json", studies.splits)
        save(run_dir / "environment.json", envrecord.collect())
        save(run_dir / "provenance.json", studies.provenance)
        train, val = (windows_with_targets(studies.windows[k]) for k in ("train", "val"))
        norm = Normalizer.fit(train, spec.prefix_s)
        norm.image_size_px = list(studies.image_shape[::-1])
        save(run_dir / "normalizer.json", norm.as_dict())
        torch.manual_seed(cfg["seed"])
        model = TransformerForecaster(
            len(HORIZONS),
            position_dims=2,
            input_features=norm.ball_features,
            ball_features=norm.ball_features,
            **cfg["models"]["transformer"],
        )
        summary = train_model(
            model,
            to_tensors(train, norm),
            to_tensors(val, norm),
            TrainConfig(**cfg["train"]),
            run_dir,
            "transformer",
            cfg["seed"],
        )
        save(run_dir / "training_summary.json", summary)
    else:
        run_dir = resume
        if (
            json.loads((run_dir / "splits.json").read_text()) != studies.splits
            or yaml.safe_load((run_dir / "config.yaml").read_text()).get("image_position")
            != "observed"
        ):
            raise ValueError(
                "Resume requires this experiment's original split and observed image position."
            )
    current = restore(shipped_run)
    candidate = restore(run_dir)
    short = restore(short_run, short=True)
    val = studies.windows["val"]
    old = means(val, positions(current, val))
    new = means(val, positions(candidate, val))
    long_win = new[-3:].mean() <= 0.98 * old[-3:].mean() and new[-3] < old[-3]
    middle_win = np.all(new[2:4] < old[2:4])
    first = 2 if long_win and middle_win else 4 if long_win else len(HORIZONS)
    sources = ["v2_short", "shipped"] + [
        "v2_position" if k >= first else "shipped" for k in range(2, 7)
    ]
    report = {
        "horizons_s": HORIZONS,
        "per_horizon_sources": sources,
        "position_run": str(run_dir),
        "shipped_sha256": current[2],
        "candidate_sha256": candidate[2],
        "short_sha256": short[2],
        "gate": "Long block requires at least 2% lower equal-weight mean at 3/4/5 and lower error at 3 s. Add both 1/2 only when both improve.",
        "validation_groups": len(studies.splits["val"]),
        "validation_targets": val["future_mask"].sum(axis=0).tolist(),
        "shipped_validation_px": old.tolist(),
        "candidate_validation_px": new.tolist(),
    }
    output.mkdir(parents=True, exist_ok=True)
    save(output / "position_selection.json", report)
    print(json.dumps(report), flush=True)
    # A losing candidate has no release destination and never needs test labels.
    if not long_win:
        return
    tested = load_racketvision(spec, splits=("test",))
    test = tested.windows["test"]
    old_test = positions(current, test)
    new_test = positions(candidate, test)
    chosen = old_test.copy()
    chosen[:, :1] = positions(short, test)[:, :1]
    chosen[:, first:] = new_test[:, first:]
    intervals = {}
    for k in range(first, len(HORIZONS)):
        valid = test["future_mask"][:, k]
        target = test["future_true"][valid, k]
        delta = np.linalg.norm(chosen[valid, k] - target, axis=-1) - np.linalg.norm(
            old_test[valid, k] - target, axis=-1
        )
        intervals[str(HORIZONS[k])] = cluster_bootstrap_mean(
            delta, test["match_id"][valid], n_boot=10000, seed=17
        )
    report.update(
        test_groups=len(tested.splits["test"]),
        test_targets=test["future_mask"].sum(axis=0).tolist(),
        selected_test_px=means(test, chosen).tolist(),
        shipped_test_px=means(test, old_test).tolist(),
        paired_mean_difference_and_95pct_px=intervals,
    )
    save(output / "position_selection.json", report)
    size = np.array(studies.image_shape[::-1], dtype=np.float32)

    def native(source):
        return NativeForecast(source[0], source[1], size)

    module = PositionTail(ShortAndLong(native(short), native(current)), native(candidate), first)
    selected = np.linspace(0, len(chosen) - 1, 100, dtype=int)
    obs = np.concatenate(
        (
            np.nan_to_num(test["prefix_obs"][selected] / size),
            test["prefix_mask"][selected, :, None],
            test["prefix_t"][selected, :, None],
        ),
        axis=-1,
    )
    write_native_model(
        module,
        obs.astype(np.float32),
        chosen[selected],
        size,
        output,
        "LongForecast",
        "RacketVision human marks",
        "transformer",
        output / "position_selection.json",
        metadata={
            "per_horizon_sources": json.dumps(sources),
            "checkpoint_sha256": json.dumps(
                {k: report[k + "_sha256"] for k in ("shipped", "candidate", "short")}
            ),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shipped-run", type=Path, default=Path("runs/m2_racketvision_long/latest")
    )
    parser.add_argument("--short-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/native-position-selected"))
    parser.add_argument(
        "--resume",
        type=Path,
        help="Reuse this experiment's trained checkpoint to rebuild the selection.",
    )
    args = parser.parse_args()
    run(args.shipped_run, args.short_run, args.output, args.resume)
