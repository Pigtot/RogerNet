# Plot frozen predictions and paired direct ball marks, without redistributing any movie frames.
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rogernet.data.dense_openings import OUT, ROOT, SIZE

DOC = ROOT / "docs/benchmarks"


def main():
    study = OUT / "study"
    report = json.loads((study / "results.json").read_text())
    rows = [r for r in json.loads((study / "test-scored.json").read_text()) if r["lead"] == 3]
    chosen = sorted(
        rows, key=lambda r: np.linalg.norm((np.array(r["prediction"]) - r["mark"]) * SIZE)
    )[(len(rows) - 1) // 2]

    def read(path):
        return json.loads(path.read_text())

    raw = read(OUT / "scans" / (chosen["clip"] + ".detections.json"))
    t = chosen["tick"] / 12
    recent = [
        o
        for o in raw["observations"]
        if max([0, t - 0.4] + [v for v in raw["trackStarts"] + raw["cuts"] if v <= t])
        <= o["t"]
        <= t
        and o.get("x") is not None
        and o.get("y") is not None
    ]
    data = {"example": chosen, "past_marks": recent, "issue_time": t, "image_size": SIZE.tolist()}
    (DOC / "dense-openings-example.json").write_text(json.dumps(data, indent=2) + "\n")
    scores = {}
    for k in ("val", "test", "atp", "atp8"):
        scores[k] = report[k]
    manifest = read(OUT / "scan-source.json")
    summary = {
        "freeze": report["freeze"],
        "fit": report["fit"],
        "release_horizons": report["release_horizons"],
        "native_parity": read(OUT / "native-parity.json"),
        "source_counts": {k: len(v) for k, v in manifest["parts"].items()},
        "scores": scores,
    }
    (DOC / "dense-openings-results.json").write_text(json.dumps(summary, indent=2) + "\n")
    fig, axes = plt.subplots(
        2, 1, figsize=(4.2, 5.2), layout="constrained", gridspec_kw={"height_ratios": [1, 1.3]}
    )
    a, b = axes
    a.set_title("A   Error on eight ATP clips", loc="left", fontweight="bold", fontsize=11)
    xx = np.arange(3)
    for marker, label, which in [
        ("o", "Trained model", "selected"),
        ("s", "Simple baseline", "strongest_simple"),
    ]:
        vals = [r["scores"][r[which]]["mean_px"] for r in report["atp8"].values()]
        a.plot(
            xx + (-0.07 if which == "selected" else 0.07),
            vals,
            marker=marker,
            markerfacecolor="black" if which == "selected" else "white",
            color="black",
            lw=0,
            markersize=6,
            label=label,
        )
    a.set(
        xticks=xx,
        xticklabels=["0.2 s\n52 targets", "0.5 s\n78 targets", "3 s\n71 targets"],
        ylabel="Mean miss (px)",
        ylim=(0, 340),
        xlim=(-0.45, 2.45),
    )
    a.legend(fontsize=8, loc="upper left", frameon=False)
    b.set_title("B   One three-second forecast", loc="left", fontweight="bold", fontsize=11)
    if recent:
        p = np.array([[o["x"], o["y"]] for o in recent]) * SIZE
        b.plot(*p.T, linestyle="-", color=".45", lw=1.0, marker=".", ms=3, label="Past detections")
    pred = np.array(chosen["prediction"]) * SIZE
    truth = np.array(chosen["mark"]) * SIZE
    b.plot(*np.array([pred, truth]).T, ls=":", color=".4", lw=1)
    b.plot(*pred, marker="o", mfc="white", mec="black", ms=7, ls="", label="Forecast")
    b.plot(*truth, marker="x", ms=7, color="black", ls="", label="Later ball mark")
    b.set(
        xlim=(0, 1920),
        ylim=(1080, 0),
        ylabel="Image y (px)",
        xlabel="Image x (px)",
        xticks=[0, 960, 1920],
        yticks=[0, 540, 1080],
        aspect="equal",
    )
    b.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=3,
        fontsize=7.4,
        frameon=False,
        handletextpad=0.2,
        columnspacing=1,
    )
    for ax in axes:
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    for fmt in ("pdf", "png"):
        fig.savefig(DOC / ("dense-openings." + fmt), dpi=220)
    print(chosen["clip"], int(chosen["tick"]), len(recent), round(np.linalg.norm(pred - truth), 1))


if __name__ == "__main__":
    main()
