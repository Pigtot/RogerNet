# Verify native hit suggestions against the frozen classifier and grade before/after forecasts on shared targets.
import json
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rogernet.acquisition.inventory import sha256_file
from rogernet.config import project_root
from rogernet.experiments.racket_hits import OUT, SIZE, events, load, raw_inputs, score, table

DOC = project_root() / "docs/benchmarks"
KINDS = ["Before", "After, full history", "After, outgoing only"]


def read(p):
    return json.loads(p.read_text())


def write(p, o):
    p.write_text(json.dumps(o, indent=2, allow_nan=False) + "\n")


def compare(labels, rows):
    ans = {}
    for part in ("official", "raw"):
        gs = {
            (g, c): (xy, e)
            for (g, c), (xy, e) in labels.items()
            if g in {9, 10} and (part == "official" or c in (1, 2))
        }
        for lead in (15, 90):
            visible = {}
            for (g, c), (xy, ev) in gs.items():
                for h in events(ev, 1):
                    if h + lead < len(xy) and np.isfinite(xy[h + lead]).all():
                        visible[f"game{g}-clip{c}", h, h + lead] = xy[h + lead]
            by = {}
            for r in rows:
                k = r["name"], r["hit"], r["target"]
                if r["part"] != part or k not in visible or r.get("xy") is None:
                    continue
                by.setdefault(k, {})[r["condition"]] = float(
                    np.linalg.norm((np.array(r["xy"]) - visible[k]) * SIZE)
                )
            common = [v for v in by.values() if all(n in v for n in KINDS)]
            ans[f"{part}_{lead / 30:g}s"] = {
                "direct_targets": len(visible),
                "available": {n: sum(n in q for q in by.values()) for n in KINDS},
                "common": len(common),
                "mean_px": {
                    n: float(np.mean([q[n] for q in common])) if common else None for n in KINDS
                },
                "post_only_closer_than_before": sum(q[KINDS[2]] < q[KINDS[0]] for q in common),
                "post_only_closer_than_full_after": sum(q[KINDS[2]] < q[KINDS[1]] for q in common),
            }
    return ans


def main():
    report = read(OUT / "racket-hit-results.json")
    result = read(OUT / "hit-replay-output.json")
    labels = load()
    raw = raw_inputs(labels)
    with (OUT / "events.pkl").open("rb") as f:
        model = pickle.load(f)
    X, _, meta, _ = table(raw, "test", include_unlabeled=True)
    pr = model.predict_proba(X)[:, 1]
    threshold = report["freeze"]["threshold"]
    running = []
    for a in result["alerts"]:
        g, c = map(int, a["name"].replace("game", "").replace("clip", "").split("-"))
        last = -99
        expected = []
        for t in meta[(meta[:, 0] == g) & (meta[:, 1] == c) & (pr >= threshold), 2]:
            if t - last >= 11:
                last = int(t)
                expected.append(last)
        assert expected == a["research"], (a["name"], expected, a["research"])
        running.extend([[g, c, t] for t in a["resetAtTrack"]])
    report["native_raw_operating"] = score(
        raw, "test", np.array(running), np.ones(len(running)), 0.5
    )
    report["native_research_alerts_equal"] = sum(len(a["research"]) for a in result["alerts"])
    report["source_docs"] = [
        "https://arxiv.org/abs/1907.03698",
        "https://huggingface.co/datasets/oweng/tracknet_preprocessd_data",
    ]
    report["app_hint_model_sha256"] = sha256_file(OUT / "ContactTiming.bin")
    report["timed_forecast_comparison"] = compare(labels, result["rows"])
    # Display the first native hint in the first predeclared clip. It is not selected by position error.
    first = result["alerts"][0]
    g, c = 9, 1
    assert first["name"] == "game9-clip1"
    t = first["resetAtTrack"][0]
    hh = min(events(labels[g, c][1], 1), key=lambda k: abs(k - (t - 4)))
    raw_xy = raw[g, c][0]
    ix = np.arange(max(0, t - 17), min(len(raw_xy), t + 8))
    dots = [[int(k), *(raw_xy[k] * SIZE).tolist()] for k in ix if np.isfinite(raw_xy[k]).all()]
    write(
        DOC / "racket-hit-example.json",
        {
            "source": first["name"],
            "source_rate_hz": 30,
            "contact_frame": hh,
            "suggested_frame": t - 4,
            "decision_frame": t,
            "ball_detections_px": dots,
        },
    )
    fig, axes = plt.subplots(2, 1, figsize=(4.35, 4.15), sharex=True, layout="constrained")
    for j, (ax, label) in enumerate(zip(axes, ("Horizontal (px)", "Vertical (px)"), strict=True)):
        ax.plot((ix - hh) / 30, raw_xy[ix, j] * SIZE[j], marker=".", ms=3, lw=1.1, color=".3")
        ax.axvline(0, color="black", ls="--", lw=1, label="Racket contact")
        ax.axvline((t - hh) / 30, color="black", ls=":", lw=1.7, label="Hint available")
        ax.set_ylabel(label)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_title("Ball motion around a racket strike", loc="left", fontsize=11, weight="bold")
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].set_xlabel("Seconds from labeled racket contact")
    for suffix in ("png", "pdf"):
        fig.savefig(DOC / ("racket-hit-timing." + suffix), dpi=220)
    write(DOC / "racket-hit-results.json", report)
    for k, v in report["timed_forecast_comparison"].items():
        print(k, v["common"], v["mean_px"])
    print(
        "native raw",
        report["native_raw_operating"]["correct"],
        report["native_raw_operating"]["false"],
    )


if __name__ == "__main__":
    main()
