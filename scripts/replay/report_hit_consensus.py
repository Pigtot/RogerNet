# Grade saved native automatic forecasts at exact later frames and draw the temporal evidence.
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rogernet.acquisition.inventory import sha256_file
from rogernet.experiments import hit_consensus as hc
from rogernet.experiments import racket_hits as base


def main():
    labels = base.load()
    result = hc.read(hc.DOC / "hit-consensus-results.json")
    rows = hc.read(hc.OUT / "issued-shots.json")
    workflow = hc.read(hc.OUT / "studio.json")
    report = {
        "issue_protocol_sha256": sha256_file(hc.DOC / "hit-consensus-issue-protocol.json"),
        "rows": [],
        "panels": {},
    }
    for part in ["original_raw", "additional_raw"]:
        totals = result["panels"][part]["candidate"]
        decisions = {
            (c["game"], c["clip"], a["issue"]): a for c in totals["clips"] for a in c["decisions"]
        }
        got = [r for r in rows if r["group"] == part]
        assert len(got) == len(decisions) and len(
            {(r["name"], r["available"]) for r in got}
        ) == len(got)
        metrics = {}
        for r in got:
            g, c = map(int, r["name"].replace("game", "").replace("clip", "").split("-"))
            ref = decisions[g, c, r["available"]]
            assert r["proposed"] == ref["proposed"]
            row = {**r, "actual_hit": ref["actual"], "targets": {}}
            if r.get("issue") is not None:
                f = r["issue"]
                xy, _ = labels[g, c]
                assert f >= r["proposed"] + 9
                panel = hc.OUT if part == "additional_raw" else base.OUT
                history = hc.read(panel / "raw" / (r["name"] + ".detections.json"))["observations"]
                mark = next(
                    p
                    for p in reversed(history)
                    if p.get("x") is not None and r["proposed"] / 30 < p["t"] <= f / 30
                )
                held = np.array([mark["x"], mark["y"]]) * base.SIZE
                for key, delta in [("half", 15), ("three", 90)]:
                    if f + delta < len(xy) and np.isfinite(xy[f + delta]).all():
                        pred = np.array(r[key]) * base.SIZE
                        measured = xy[f + delta] * base.SIZE
                        row["targets"][key] = {
                            "frame": f + delta,
                            "label_px": measured.tolist(),
                            "last_observed_px": held.tolist(),
                            "repeat_last_error_px": float(np.linalg.norm(held - measured)),
                            "predicted_px": pred.tolist(),
                            "error_px": float(np.linalg.norm(pred - measured)),
                        }
            report["rows"].append(row)
        eligible = [r for r in report["rows"] if r["group"] == part]
        for key in ["half", "three"]:
            err = [r["targets"][key]["error_px"] for r in eligible if key in r["targets"]]
            metrics[key] = {
                "scored": len(err),
                "mean_px": float(np.mean(err)) if err else None,
                "within_one_percent_diagonal": int(
                    np.count_nonzero(np.array(err) <= np.hypot(*base.SIZE) / 100)
                ),
            }
        report["panels"][part] = {
            "contacts": totals["total"]["contacts"],
            "detections": len(got),
            "issued": sum(r.get("issue") is not None for r in got),
            "error": metrics,
        }
    z = report["panels"]
    for k in z:
        print(k, z[k])
    hc.write(hc.DOC / "hit-consensus-shots.json", report)
    # First directly labeled three-second endpoint in stable source order. Its error does not determine selection.
    sample = next(
        r
        for r in sorted(report["rows"], key=lambda r: (r["group"], r["name"], r["available"]))
        if "three" in r["targets"]
    )
    part = hc.OUT if sample["group"] == "additional_raw" else base.OUT
    track = hc.read(part / "raw" / (sample["name"] + ".detections.json"))
    obs = [
        [p["t"], p["x"] * 1280, p["y"] * 720]
        for p in track["observations"]
        if p.get("x") is not None and sample["issue"] / 30 - 0.45 <= p["t"] <= sample["issue"] / 30
    ]
    hc.write(hc.DOC / "hit-consensus-example.json", {"case": sample, "observed_ball_px": obs})
    fig, (a, b) = plt.subplots(2, 1, figsize=(4.85, 5.9), layout="constrained")
    a.set_title("A   After a detected strike", loc="left", fontsize=11, weight="bold")
    names = ["Validation", "Test", "Original four", "Additional eight"]
    totals = [x["candidate"]["total"] for x in result["panels"].values()]
    y = np.arange(len(totals))
    for key, marker, label in [
        ("precision", "s", "Correct calls / all calls"),
        ("recall", "o", "Strikes found / all strikes"),
    ]:
        a.plot(
            [100 * x[key] for x in totals],
            y,
            ls="",
            marker=marker,
            mfc="black" if key == "precision" else "white",
            mec="black",
            color="black",
            ms=6,
            label=label,
        )
    a.axvline(95, color=".55", ls=":", lw=0.8)
    a.set(yticks=y, yticklabels=names, xlim=(0, 105), xlabel="Percent", ylim=(3.65, -0.65))
    a.legend(loc="lower left", ncol=1, fontsize=7, frameon=False)
    b.set_title("B   First scored three-second example", loc="left", fontsize=11, weight="bold")
    arr = np.array(obs)
    b.plot(arr[:, 1], arr[:, 2], color=".35", lw=1, marker=".", ms=3, label="Observed before issue")
    tg = sample["targets"]["three"]
    b.plot(
        *tg["predicted_px"], marker="o", mfc="white", mec="black", ls="", label="Forecast at +3 s"
    )
    b.plot(*tg["label_px"], marker="x", color="black", ls="", label="Ball at +3 s")
    b.set(
        xlim=(0, 1280),
        ylim=(720, 0),
        aspect="equal",
        xlabel="Image x (px)",
        ylabel="Image y (px)",
        xticks=[0, 640, 1280],
        yticks=[0, 360, 720],
    )
    b.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=3,
        fontsize=7,
        handletextpad=0.3,
        columnspacing=0.7,
        frameon=False,
    )
    for ax in [a, b]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    for ext in ["png", "pdf"]:
        fig.savefig(hc.DOC / ("hit-consensus." + ext), dpi=220)
    assert workflow["decisions"] == sum(
        x["candidate"]["total"]["correct"] + x["candidate"]["total"]["false"]
        for x in result["panels"].values()
    )


if __name__ == "__main__":
    main()
