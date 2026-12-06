# Grade native movie-only forecasts against withheld reviewed positions at exact target timestamps.
import argparse
import csv
import json
import statistics as stat
from pathlib import Path

from score_ball_tracking import sha

from rogernet.evaluation.ball_tracking import DEVELOPMENT, HELD_OUT, grade_forecast_targets

METHODS = ("Repeat last detection", "Transformer", "GRU", "PINN")
LEADS = (0.5, 3.0, 5.0)


def summarize(rows):
    paired = [r["errors_px"] for r in rows if r["errors_px"]]
    if any(set(r) != set(METHODS) for r in paired):
        raise ValueError("Methods were not scored on identical targets")
    out = {
        "eligible_visible_targets": len(rows),
        "issued": sum(r["issued"] for r in rows),
        "uses_prior_shot": sum(r["uses_prior_shot"] for r in rows),
        "paired": len(paired),
        "coverage": len(paired) / len(rows) if rows else None,
        "methods": {},
    }
    for method in METHODS:
        errors = [r[method] for r in paired]
        deltas = [r[method] - r[METHODS[0]] for r in paired]
        out["methods"][method] = {
            "mean_px": stat.mean(errors) if errors else None,
            "median_px": stat.median(errors) if errors else None,
            "mean_delta_vs_repeat_px": stat.mean(deltas) if deltas else None,
            "closer_than_repeat": sum(d < 0 for d in deltas),
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--library", type=Path, default=Path("outputs/Match Library"))
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--forecasts", type=Path, required=True)
    p.add_argument(
        "--raw-scores",
        type=Path,
        required=True,
        help="The verified raw tracking scores.json for this split",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    scores = json.loads(args.raw_scores.read_text())
    sources = DEVELOPMENT if scores["split"] == "development" else HELD_OUT
    if set(scores["source_matches"]) != sources:
        raise ValueError("Wrong source split")
    rows, files = [], {}
    model_hashes = None
    for clip, info in scores["clips"].items():
        ref_path = args.library / (clip + ".roger.json")
        raw_path = args.raw / (clip + ".detections.json")
        pred_path = args.forecasts / (clip + ".forecasts.json")
        ref, pred = json.loads(ref_path.read_text()), json.loads(pred_path.read_text())
        if (
            info["movie_sha256"] != pred["movieSHA256"]
            or info["raw_sha256"] != pred["rawSHA256"]
            or sha(raw_path) != pred["rawSHA256"]
            or sha(ref_path) != info["reference_sha256"]
        ):
            raise ValueError(f"Changed inputs for {clip}")
        if (
            pred["detectorSHA256"] != info["scan_sha256"]
            or pred["frameCount"] != info["video_frames"]
        ):
            raise ValueError(f"Scanner binary or decoded frame count mismatch for {clip}")
        if model_hashes is None:
            model_hashes = pred["modelFilesSHA256"]
        if model_hashes != pred["modelFilesSHA256"]:
            raise ValueError("Mixed model bundles")
        files[clip] = {
            "movie_sha256": pred["movieSHA256"],
            "replay_sha256": pred["executableSHA256"],
            "forecasts_sha256": sha(pred_path),
            "attempts_on_all_movie_frames": pred["attempted"],
        }
        for lead in LEADS:
            for row in grade_forecast_targets(
                ref["observations"],
                ref["cuts"],
                pred["forecasts"],
                info["width"],
                info["height"],
                lead,
            ):
                rows.append(dict(clip=clip, match=info["match"], **row))
    if len({f["replay_sha256"] for f in files.values()}) != 1:
        raise ValueError("Mixed replays")
    report = {
        "split": scores["split"],
        "files": files,
        "compiled_model_files_sha256": model_hashes,
        "results": {},
    }
    summary = [
        "# Forecasts from raw detections",
        "",
        "Cutoffs are the exact target movie timestamp minus the stated lead. All models and repeat-last receive only earlier camera observations. Every visible reviewed target with a nonnegative cutoff in the same reference camera shot contributes to the denominator. A cross-shot input accidentally used by the detector is recorded separately and cannot receive credit. Pixel errors cover identical forecastable cutoffs for all four methods. The app's freshness, identity and sparsity rules can leave a target unforecastable. These replay cutoffs are independent of display refresh rate.",
        "",
        "| Scope | Lead | Paired / eligible | Earlier-shot input | Repeat-last mean | Transformer mean | GRU mean | PINN mean |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lead in LEADS:
        eligible = [r for r in rows if r["horizon"] == lead]
        scopes = {"All": eligible}
        for key in sorted(sources):
            scopes["Match " + key] = [r for r in eligible if r["match"] == key]
        for key, info in scores["clips"].items():
            scopes["Clip " + info["title"]] = [r for r in eligible if r["clip"] == key]
        result = {key: summarize(part) for key, part in scopes.items()}
        report["results"][str(lead)] = result
        for key, part in result.items():
            values = [part["methods"][m]["mean_px"] for m in METHODS]
            cells = [
                key,
                f"+{lead:g} s",
                f"{part['paired']} / {part['eligible_visible_targets']}",
                str(part["uses_prior_shot"]),
            ]
            cells += [f"{v:.1f} px" if v is not None else "—" for v in values]
            summary.append("| " + " | ".join(cells) + " |")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "forecast_scores.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (args.out / "forecast_scores.md").write_text("\n".join(summary) + "\n")
    with (args.out / "targets.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "clip",
                "match",
                "horizon",
                "cutoff",
                "target",
                "issued",
                "uses_prior_shot",
                *METHODS,
            ],
        )
        writer.writeheader()
        for row in rows:
            errors = row.pop("errors_px")
            writer.writerow(dict(**row, **errors))
    for line in summary:
        if line.startswith("| All |"):
            print(line)


if __name__ == "__main__":
    main()
