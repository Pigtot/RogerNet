# Draw two fixed error quantiles from actual held-out forecasts, with saved scoring coordinates.
from __future__ import annotations

import json
import pickle
import subprocess
from pathlib import Path

import matplotlib
import numpy as np

from rogernet.data.ace_contacts import SCALE, load_release
from rogernet.experiments.ace_first_contact import write
from rogernet.experiments.contact_ranking import ROOT, choose, digest, feature

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

OUT = ROOT / "outputs/flight-turn"
DOC = ROOT / "docs/benchmarks"


def examples():
    spec = json.loads((DOC / "contact-turn-results.json").read_text())
    checkpoint = OUT / "research-ensemble.pkl"
    if digest(checkpoint) != spec["candidate_sha256"]:
        raise ValueError("Wrong frozen private model")
    net = pickle.loads(checkpoint.read_bytes())
    look = {(r["key"], r["tick"]): r for r in json.loads((OUT / "test-paths.json").read_text())}
    seqs = {s.key: s for s in load_release()[0]}
    rows = sorted(
        (
            r
            for r in json.loads((OUT / "test-events.json").read_text())
            if r["warning_frames"] == 12 and r["status"] == "issued"
        ),
        key=lambda r: r["px"],
    )
    requests = []
    records = []
    for ordinal, f in [("Median", 0.5), ("90th percentile", 0.9)]:
        ref = rows[round((len(rows) - 1) * f)]
        s = seqs[ref["clip"]]
        h = int(ref["contact_frame"] - s.first)
        i = h - 12
        r = look[s.key, i]
        b, p = np.array(r["base"]), np.array(r["paths"]).reshape(-1, 9)
        correction = net.predict([feature(s, i, b, p)])[0]
        q, j = choose(b, p, correction, spec["test"]["weight"])
        # Serialize only the prefix. The example-producing executable has no future movie positions.
        marks = [
            {"t": k / 30, "x": x / 1280, "y": y / 720} if np.isfinite(x + y) else {"t": k / 30}
            for k, (x, y) in enumerate(s.xy[: i + 1])
        ]
        requests.append(
            {"key": s.key, "court": s.court, "marks": marks, "ticks": [i], "pathIndex": j}
        )

        def track(ticks, s=s, i=i):
            return [
                [(k - i) / 30, *s.xy[k].tolist()]
                if np.isfinite(s.xy[k]).all()
                else [(k - i) / 30, None, None]
                for k in ticks
            ]

        records.append(
            {
                "quantile": ordinal,
                "game": s.game,
                "clip": s.key,
                "issue_frame": i + s.first,
                "contact_frame": int(h + s.first),
                "lead": 0.4,
                "candidate_error_px": ref["px"],
                "expected_center_px": (q[:2] * SCALE).tolist(),
                "baseline_error_px": float(np.linalg.norm(b[:2] * SCALE - s.xy[h])),
                "actual_center_px": s.xy[h].tolist(),
                "past": track(range(max(0, i - 9), i + 1)),
                "later_marks": track(range(i + 1, h + 1)),
            }
        )
    write(OUT / "figure-requests.json", requests)
    subprocess.run(
        [
            str(ROOT / "build/flight-ranking/replay"),
            str(Path.home() / "Applications/RogerNet.app/Contents/Resources"),
            str(OUT / "figure-requests.json"),
            str(OUT / "figure-forecasts.json"),
            "--turns",
        ],
        check=True,
    )
    for a, r in zip(records, json.loads((OUT / "figure-forecasts.json").read_text()), strict=True):
        for key in ("nativeTrace", "researchTrace"):
            series = np.array(r[key]) * [1, 1280, 720]
            a[key] = series.tolist()
        if not np.allclose(a["researchTrace"][-1][1:], a["expected_center_px"], atol=1e-6):
            raise ValueError("Rendered and scored contacts disagree")
    write(DOC / "contact-ranking-examples.json", records)
    return records


def plot(records):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(5.05, 6.65))
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.09, top=0.78, hspace=0.56)
    fig.text(
        0.07,
        0.982,
        "First-bounce forecasts on two held-out rallies",
        fontweight="bold",
        size=12,
        va="top",
    )
    handles = [
        Line2D([], [], color=".25", ls="--", marker="^", ms=3.4, label="Installed flight"),
        Line2D(
            [], [], color="black", lw=1.8, marker="s", ms=3.4, mfc="white", label="Research flight"
        ),
        Line2D([], [], ls="", marker=".", color=".4", label="Later ball marks"),
        Line2D([], [], ls="", marker="x", color="black", label="Marked bounce"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.947),
        ncol=2,
        frameon=False,
        handlelength=2.2,
        columnspacing=2.4,
    )
    for ax, r in zip(axes, records, strict=True):
        past, actual, native, study = [
            np.asarray(r[k], dtype=float)
            for k in ("past", "later_marks", "nativeTrace", "researchTrace")
        ]
        ax.plot(past[:, 1], past[:, 2], color=".5", lw=0.9)
        ax.plot(*past[-1, 1:], marker="o", ms=5, mfc="white", mec="black", zorder=3)
        ax.plot(native[:, 1], native[:, 2], "--", color=".25", lw=1.3)
        ax.plot(study[:, 1], study[:, 2], "-", color="black", lw=1.6)
        ax.plot(actual[:, 1], actual[:, 2], ".", color=".45", ms=3.4)
        ax.plot(*r["actual_center_px"], marker="x", mew=2, ms=8, color="black")
        ax.plot(*native[-1, 1:], marker="^", ms=4, color=".25")
        ax.plot(*study[-1, 1:], marker="s", ms=4, mfc="white", mec="black")
        ax.set_title(
            f"{r['quantile']} research miss · game {r['game']}",
            loc="left",
            fontweight="bold",
            size=10,
            pad=16,
        )
        ax.text(
            0,
            1.02,
            f"Installed {r['baseline_error_px']:.0f} px    Research {r['candidate_error_px']:.0f} px",
            transform=ax.transAxes,
            fontsize=8,
        )
        ax.set(xlabel="Horizontal image position (px)", ylabel="Vertical position (px)")
        ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="datalim")
        ax.tick_params(labelsize=8)
        ax.margins(0.12)
    for ext in ("png", "pdf"):
        fig.savefig(DOC / f"contact-ranking-examples.{ext}", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(examples())
