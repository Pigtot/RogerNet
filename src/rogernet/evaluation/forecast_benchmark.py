# Compare per-window distances and estimate uncertainty by resampling whole test groups.
from __future__ import annotations

import numpy as np

from rogernet.evaluation.metrics import cluster_bootstrap_mean
from rogernet.run_io import write_csv


def summarize_benchmark(error_by_seed, test, cfg, run):
    kw = {"n_boot": cfg["bootstrap"]["draws"], "seed": cfg["bootstrap"]["seed"]}
    # Average *distances* across repeat fits. Averaging coordinates would score an ensemble.
    methods = list(dict.fromkeys(name for name, _ in error_by_seed))
    mean_errors = {
        name: np.mean([err for (method, _), err in error_by_seed.items() if method == name], axis=0)
        for name in methods
    }
    totals, scores, paired, per_seed = [], [], [], []
    for j, horizon in enumerate(cfg["window"]["horizons_s"]):
        kept = test["future_mask"][:, j]
        groups = test["match_id"][kept]
        for (name, seed), errors in error_by_seed.items():
            values = errors[kept, j]
            per_seed.append(
                {"method": name, "seed": seed, "horizon_s": horizon, "mean_error_px": values.mean()}
            )
            for group in np.unique(groups):
                in_group = values[groups == group]
                totals.append(
                    {
                        "method": name,
                        "seed": seed,
                        "horizon_s": horizon,
                        "group": group,
                        "n_targets": len(in_group),
                        "sum_error_px": in_group.sum(),
                    }
                )
        for name in methods:
            values = mean_errors[name][kept, j]
            avg, lo, hi = cluster_bootstrap_mean(values, groups, **kw)
            shared = {
                "horizon_s": horizon,
                "n_targets": int(kept.sum()),
                "n_groups": len(np.unique(groups)),
                "n_eligible_windows": len(kept),
            }
            scores.append(
                dict(method=name, mean_error_px=avg, ci_low_px=lo, ci_high_px=hi, **shared)
            )
            if name != "RogerNet":
                delta = mean_errors["RogerNet"][kept, j] - values
                diff, lo, hi = cluster_bootstrap_mean(delta, groups, **kw)
                paired.append(
                    dict(comparator=name, mean_delta_px=diff, ci_low_px=lo, ci_high_px=hi, **shared)
                )
    for filename, rows in (
        ("scores", scores),
        ("paired", paired),
        ("per_seed", per_seed),
        ("group_totals", totals),
    ):
        write_csv(run / f"{filename}.csv", rows)
