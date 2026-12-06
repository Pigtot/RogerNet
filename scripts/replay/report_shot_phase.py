# Independently match saved predictions to raw video targets and plot original label times.
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rogernet.data.shot_phase import ROOT
from rogernet.experiments import racket_hits
from rogernet.experiments.shot_phase import DIRECTORY, write_json

DOC = ROOT / "docs/benchmarks"


def load_json(path):
    return json.loads(path.read_text())


def audit():
    baseline = load_json(DOC / "hit-consensus-shots.json")["rows"]
    labels = racket_hits.load()
    available = {(r["name"], r["issue"]): r for r in baseline if "three" in r["targets"]}
    native_max_difference = 0.0
    fraction = {}
    example = None
    for panel in ("test_tracknet", "test_coords", "val_coords"):
        with np.load(DIRECTORY / (panel + "-predictions.npz")) as data:
            unique = set()
            returns = {15: [], 90: []}
            for index, (name, tick) in enumerate(zip(data["name"], data["tick"], strict=True)):
                game, clip = map(int, name.replace("game", "").replace("clip", "").split("-"))
                coordinates, events = labels[game, clip]
                hits = np.asarray(racket_hits.events(events, 1))
                for lead, counts in returns.items():
                    count = np.sum((hits > tick) & (hits <= tick + lead))
                    counts.append(int(count))
                assert returns[90][-1] == data["future"][index]
                if panel != "test_tracknet":
                    continue
                ref = available[(name, tick)]
                unique.add((name, tick))
                np.testing.assert_allclose(
                    data["y"][index] * racket_hits.SIZE,
                    ref["targets"]["three"]["label_px"],
                    atol=1e-7,
                    rtol=0,
                )
                difference = np.linalg.norm(
                    (np.array(ref["three"]) - data["installed"][index]) * racket_hits.SIZE
                )
                native_max_difference = max(native_max_difference, float(difference))
                if example is None or (name, int(tick)) < (
                    example["movie"],
                    example["issue_frame"],
                ):
                    example = {
                        "movie": str(name),
                        "issue_frame": int(tick),
                        "labelled_later_hits": hits[(hits > tick) & (hits <= tick + 90)].tolist(),
                        "measured_x_px": [
                            [int(f), float(coordinates[f, 0] * 1280)]
                            for f in range(tick, tick + 91)
                            if np.isfinite(coordinates[f]).all()
                        ],
                        "endpoint_px": {
                            k: (data[k][index] * racket_hits.SIZE).tolist()
                            for k in ("installed", "ball", "strike", "y")
                        },
                    }
            if panel == "test_tracknet":
                assert (
                    unique == set(available) and len(unique) == 16 and native_max_difference < 1e-6
                )
            fraction[panel] = {
                str(k / 30): {
                    "targets": len(v),
                    "at_least_one": int(np.count_nonzero(v)),
                    "contact_counts": {str(n): v.count(n) for n in sorted(set(v))},
                }
                for k, v in returns.items()
            }
    result = {
        "old_endpoints_matched": len(available),
        "max_endpoint_difference_px": native_max_difference,
        "later_racket_contacts": fraction,
        "validation_choices": {
            k: v["selected"] for k, v in load_json(DIRECTORY / "frozen.json")["choices"].items()
        },
    }
    write_json(DOC / "shot-phase-audit.json", result)
    write_json(DOC / "shot-phase-example.json", example)
    return example


def plot(example):
    report = load_json(DOC / "shot-phase-results.json")["panels"]
    groups = [
        ("val_coords", "TrackNet coordinates · validation"),
        ("val_rv", "RacketVision raw · validation"),
        ("test_coords", "TrackNet coordinates · test"),
        ("test_rv", "RacketVision raw · test"),
        ("test_tracknet", "TrackNet raw · 12 clips"),
        ("atp_atp", "ATP raw · 8 clips"),
    ]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(5.25, 6.1), layout="constrained")
    rows = np.arange(len(groups))
    for key, symbol, name in [
        ("ball", "s", "Ball history"),
        ("strike", "o", "Ball and strike history"),
    ]:
        changes = [
            100
            * (
                report[g]["scores"][key]["mean_px"] / report[g]["scores"]["installed"]["mean_px"]
                - 1
            )
            for g, _ in groups
        ]
        top.plot(
            changes,
            rows + (0.09 if key == "ball" else -0.09),
            symbol,
            ms=5,
            mec="black",
            mfc="white" if key == "ball" else "black",
            label=name,
        )
    top.axvline(0, c=".45", lw=0.9)
    top.set(
        yticks=rows,
        yticklabels=[s for _, s in groups],
        ylim=(5.6, -0.6),
        xlabel="Change in mean miss from build 18 (%)",
    )
    top.legend(
        loc="upper center", bbox_to_anchor=(0.40, -0.21), ncol=2, fontsize=7.8, frameon=False
    )
    top.set_title("A   Three seconds after issue", loc="left", fontsize=11, weight="bold")
    measured = np.full(91, np.nan)
    start = example["issue_frame"]
    for frame, value in example["measured_x_px"]:
        measured[frame - start] = value
    bottom.plot(np.arange(91) / 30, measured, color=".34", lw=1.1, label="Measured ball")
    for i, frame in enumerate(example["labelled_later_hits"]):
        bottom.axvline(
            (frame - start) / 30, c=".4", lw=0.9, ls=":", label="Racket contact" if i == 0 else None
        )
    for key, symbol, name in [("installed", "s", "Build 18"), ("strike", "o", "Strike model")]:
        bottom.plot(
            [3],
            [example["endpoint_px"][key][0]],
            symbol,
            ms=6,
            mec="black",
            mfc="white" if key == "installed" else "black",
            label=name,
        )
    bottom.set(xlim=(-0.05, 3.08), xlabel="Seconds from forecast", ylabel="Ball image x (px)")
    bottom.set_title("B   One raw match clip", loc="left", fontsize=11, weight="bold")
    bottom.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=7.8, frameon=False
    )
    for axis in (top, bottom):
        axis.tick_params(labelsize=8)
        axis.spines[["top", "right"]].set_visible(False)
    for ext in ("png", "pdf"):
        fig.savefig(DOC / ("shot-phase." + ext), dpi=220)


if __name__ == "__main__":
    plot(audit())
