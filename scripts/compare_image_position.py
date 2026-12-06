# Compare matched RacketVision runs on identical held-out labels and save paired error intervals.
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from rogernet.evaluation.metrics import cluster_bootstrap_mean, step_errors


def compare(masked: Path, observed: Path) -> Path:
    configs = [yaml.safe_load((p / "config.yaml").read_text()) for p in (masked, observed)]
    modes = [cfg.pop("image_position", None) for cfg in configs]
    if modes != ["masked", "observed"] or configs[0] != configs[1]:
        raise ValueError("Supply masked and observed runs with matching seed and settings")
    for filename in ("splits.json", "data/provenance.json"):
        if json.loads((masked / filename).read_text()) != json.loads((observed / filename).read_text()):
            raise ValueError(f"Runs differ in {filename}")

    file = "data/test_predictions.npz"
    rows = []
    with np.load(masked / file) as control, np.load(observed / file) as treated:
        # Subtract errors only after checking the order, cutoff, input evidence and scoring labels.
        for key in ("nominal_horizons_s", "match_id", "clip_id", "t0", "prefix_obs", "prefix_t",
                    "prefix_mask", "target_frame", "future_t", "future_true", "future_mask"):
            np.testing.assert_array_equal(control[key], treated[key], err_msg=key)
        for model in ("GRU", "transformer"):
            before = step_errors(control[model], control["future_true"])
            after = step_errors(treated[model], treated["future_true"])
            for h, horizon in enumerate(control["nominal_horizons_s"]):
                valid = control["future_mask"][:, h]
                groups = control["match_id"][valid]
                delta = after[valid, h] - before[valid, h]
                mean = float(delta.mean()) if len(delta) else None
                lo = hi = None
                if len(np.unique(groups)) > 1:
                    mean, lo, hi = cluster_bootstrap_mean(delta, groups, seed=configs[0]["seed"])
                rows.append({
                    "seed": configs[0]["seed"], "model": model, "horizon_s": horizon,
                    "targets": len(delta), "groups": len(np.unique(groups)),
                    "masked_px": float(before[valid, h].mean()) if len(delta) else None,
                    "observed_px": float(after[valid, h].mean()) if len(delta) else None,
                    "observed_minus_masked_px": mean, "ci_low_px": lo, "ci_high_px": hi,
                })
    path = observed / "data/image_position_effect.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare observed and masked last-ball image position.")
    parser.add_argument("masked", type=Path)
    parser.add_argument("observed", type=Path)
    args = parser.parse_args()
    print(compare(args.masked, args.observed))
