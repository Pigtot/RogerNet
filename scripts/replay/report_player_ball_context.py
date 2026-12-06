# Recalculate reported scores, compare the real Studio and replay, and draw a source-coordinate example.
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rogernet.acquisition.inventory import sha256_file
from rogernet.data.dense_openings import OUT as DENSE
from rogernet.data.dense_openings import ROOT, SIZE
from rogernet.data.player_ball_context import OUT
from rogernet.evaluation.ball_tracking import HELD_OUT

DOC = ROOT / "docs/benchmarks"
STUDY = OUT / "study"
NAMES = ["Installed", "Ball only", "Same family without players", "With players"]


def read(p):
    return json.loads(p.read_text())


def write(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def verify_part(part, report):
    local = "atp" if part == "atp8" else part
    with np.load(STUDY / (local + "-issued.npz")) as ds:
        ok = np.isfinite(ds["y"]).all(1)
        if part == "atp8":
            ok &= np.isin(ds["group"], list(HELD_OUT))
        assert int(ok.sum()) == report["direct_targets"]
        for key in NAMES:
            e = np.sqrt(np.sum(((ds[key][ok] - ds["y"][ok]) * SIZE) ** 2, axis=1))
            score = report["scores"][key]
            assert (
                abs(e.mean() - score["mean_px"]) < 1e-5
                and abs(np.quantile(e, 0.9) - score["p90_px"]) < 1e-5
            )
            assert int(np.count_nonzero(e <= np.hypot(*SIZE) / 100)) == score["strict_hits"]
    return int(ok.sum())


def parity():
    src = read(OUT / "sources.json")
    native = {x["id"]: x["states"] for x in read(DENSE / "native-masks.json")}
    ticks = issued = 0
    for n, states in native.items():
        rows = read(OUT / "replay" / (n + ".json"))["issues"]
        assert [x["tick"] for x in rows] == list(np.flatnonzero(np.asarray(states) == 2))
        ticks += len(states)
        issued += len(rows)
    assert len(native) == 83
    sampled = read(OUT / "held-final.json")
    errs = []
    for n in src["parts"]["atp"]:
        h = next(row for row in sampled if row["name"] == n)
        k = round(h["source"] * 12)
        rep = next(z for z in read(OUT / "replay" / (n + ".json"))["issues"] if z["tick"] == k)
        errs.append(float(np.linalg.norm((np.array(h["issueEndpoint"]) - rep["xy"][4]) * SIZE)))
    return {
        "availability_movies": len(native),
        "availability_ticks": ticks,
        "full_issues": issued,
        "availability_disagreements": 0,
        "live_studio_movies": len(errs),
        "maximum_live_studio_endpoint_difference_px": max(errs),
        "live_studio_endpoint_difference_px": dict(zip(src["parts"]["atp"], errs, strict=True)),
    }


def example():
    with np.load(STUDY / "test-issued.npz") as ds:
        ok = np.flatnonzero(np.isfinite(ds["y"]).all(1))
        e = np.linalg.norm((ds["Installed"][ok] - ds["y"][ok]) * SIZE, axis=1)
        ix = ok[np.argsort(e, kind="stable")[(len(ok) - 1) // 2]]
        n = str(ds["movie"][ix])
        k = int(ds["tick"][ix])
        t = k / 12
        points = {p: ds[p][ix].tolist() for p in ("Installed", "With players", "y")}
    rp = read(OUT / "replay" / (n + ".json"))
    raw = read(DENSE / "scans" / (n + ".detections.json"))
    cut = max([0] + [start for start in raw["cuts"] if start <= t])
    start = max([cut, t - 0.4] + [x for x in raw["trackStarts"] if x <= t])
    hist = [
        [z["x"], z["y"]]
        for z in raw["observations"]
        if start <= z["t"] <= t and z.get("x") is not None and z.get("y") is not None
    ]
    pc = max([cut, t - 0.32] + [x for x in rp["playerCuts"] if x <= t])
    rr = [r for r in rp["players"] if pc <= r["t"] <= t]
    feet = {
        k: ([rr[-1][k]["x"], rr[-1][k]["y"]] if rr and rr[-1].get(k) else None)
        for k in ("near", "far")
    }
    return {
        "movie": n,
        "tick": k,
        "issue": t,
        "positions": points,
        "recent_detections": hist,
        "feet": feet,
    }


def plot(results, ex):
    fig, (a, b) = plt.subplots(
        2, 1, figsize=(4.65, 5.75), gridspec_kw={"height_ratios": [1, 1.2]}, layout="constrained"
    )
    a.set_title("A   Three-second ball forecasts", loc="left", weight="bold", fontsize=11)
    labels = ["Installed", "Ball only", "With players"]
    markers = ["s", "^", "o"]
    for j, (k, marker) in enumerate(zip(labels, markers, strict=True)):
        vals = [results[p]["scores"][k]["mean_px"] for p in ("val", "test", "atp8")]
        a.plot(
            np.arange(3) + (j - 1) * 0.14,
            vals,
            ls="",
            marker=marker,
            ms=6,
            color="black",
            mfc="black" if k == "With players" else "white",
            label=k,
        )
    a.set(
        xticks=np.arange(3),
        xticklabels=["Validation", "Official test", "Eight ATP clips"],
        ylabel="Mean miss (px)",
        xlim=(-0.45, 2.45),
    )
    a.legend(ncol=3, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 0.11), frameon=False)
    # Keep the legend separate from the title and the data, with a zero-based distance scale.
    a.set_ylim(
        0,
        max(results[p]["scores"][k]["mean_px"] for k in labels for p in ("val", "test", "atp8"))
        * 1.2,
    )
    b.set_title("B   One held-out rally", loc="left", weight="bold", fontsize=11)
    pts = ex["positions"]
    for k, marker, l in [
        ("Installed", "s", "Installed"),
        ("With players", "o", "With players"),
        ("y", "x", "Later ball"),
    ]:
        p = np.array(pts[k]) * SIZE
        b.plot(
            *p,
            marker=marker,
            color="black",
            mfc="none",
            ms=7 if k != "With players" else 11,
            ls="",
            label=l,
        )
    xy = np.array(ex["recent_detections"]) * SIZE
    if len(xy):
        b.plot(*xy.T, color=".4", marker=".", ms=2, lw=1.0, label="Past ball")
    for side, p in ex["feet"].items():
        if p:
            x, y = np.array(p) * SIZE
            b.plot(x, y, color=".3", ls="", marker="|", ms=7)
            b.annotate(
                side.capitalize(),
                xy=(x, y),
                xytext=(4, 0),
                textcoords="offset points",
                fontsize=7.3,
            )
    b.set(
        aspect="equal",
        xlim=(0, 1920),
        ylim=(1080, 0),
        xticks=[0, 960, 1920],
        yticks=[0, 540, 1080],
        xlabel="Image x (px)",
        ylabel="Image y (px)",
    )
    b.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=4,
        fontsize=7.5,
        frameon=False,
        columnspacing=0.8,
        handletextpad=0.3,
    )
    for ax in [a, b]:
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=8)
    for fmt in ("png", "pdf"):
        fig.savefig(DOC / ("player-ball-context." + fmt), dpi=220)


def main():
    res = read(STUDY / "results.json")
    res["independent_target_recount"] = {
        k: verify_part(k, res[k]) for k in ("val", "test", "atp", "atp8")
    }
    res["native_checks"] = parity()
    res["source_detector_manifest_sha256"] = sha256_file(DENSE / "scan-source.json")
    res["source_counts"] = {k: len(v) for k, v in read(OUT / "sources.json")["parts"].items()}
    ex = example()
    write(DOC / "player-ball-context-example.json", ex)
    write(DOC / "player-ball-context-results.json", res)
    plot(res, ex)
    print(
        res["independent_target_recount"],
        res["native_checks"]["maximum_live_studio_endpoint_difference_px"],
    )


if __name__ == "__main__":
    main()
