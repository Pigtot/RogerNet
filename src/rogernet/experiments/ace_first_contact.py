# Train and grade a first-contact predictor against the native flight fit on separate games.
from __future__ import annotations

import argparse
import hashlib
import json
import plistlib
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from rogernet.config import project_root
from rogernet.data.ace_contacts import HORIZON, SCALE, WINDOW, load_release, prefix, target
from rogernet.models.time_series import InvertedTransformer

ROOT = project_root()
PROTOCOL = ROOT / "docs/benchmarks/ace-first-bounce-protocol.json"
DEFAULT_OUT = ROOT / "outputs/ace-bounce-study/first-contact"


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def issues(s):
    return sorted(
        {int(h - w) for h in s.first_contacts for w in (12, 6) if h >= w}
        | set(range(0, len(s.xy), 6))
    )


def run_native(seqs, out, exe, resources):
    inputs = []
    for s in seqs:
        marks = [
            {"t": i / 30, "x": x / 1280, "y": y / 720}
            if np.isfinite(x + y)
            else {"t": i / 30, "x": None, "y": None}
            for i, (x, y) in enumerate(s.xy)
        ]
        inputs.append({"key": s.key, "court": s.court, "marks": marks, "ticks": issues(s)})
    write(out / "native-input.json", inputs)
    subprocess.run(
        [
            str(exe),
            str(resources),
            str(out / "native-input.json"),
            str(out / "native-forecasts.json"),
        ],
        check=True,
    )
    native = json.loads((out / "native-forecasts.json").read_text())
    return {(r["key"], r["tick"]): np.array([r["x"], r["y"], r["lead"]]) for r in native}


def examples(seqs):
    xx, yy = [], []
    for s in seqs:
        for i in range(0, len(s.xy), 2):
            label = target(s, i)
            data = prefix(s.xy, i)
            if label is None or data is None:
                continue
            x, anchor = data
            if label is False:
                y = [0.0, 0.0, 0.0, 0.0]
            else:
                p, t = label
                y = [*((p / SCALE - anchor) * 4), (t / HORIZON - 0.5) * 2, 1.0]
            xx.append(x)
            yy.append(y)
    return torch.tensor(np.stack(xx)), torch.tensor(yy, dtype=torch.float32)


def loss(output, y, positive_weight):
    positive = y[:, 3] == 1
    regression = (
        F.smooth_l1_loss(output[positive, :3], y[positive, :3], beta=0.15)
        if positive.any()
        else output.sum() * 0
    )
    return regression + 0.35 * F.binary_cross_entropy_with_logits(
        output[:, 3], y[:, 3], pos_weight=positive_weight
    )


def learn(train, val, out):
    torch.manual_seed(19)
    torch.set_num_threads(4)
    x, y = examples(train)
    vx, vy = examples(val)
    pos = y[:, 3].sum()
    weight = (len(y) - pos) / pos
    net = InvertedTransformer(
        1, prefix_steps=WINDOW, input_features=8, position_dims=4, d_model=32, heads=4, ff=64
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    best = float("inf")
    log = []
    for epoch in range(1, 41):
        net.train()
        for ix in torch.randperm(len(y)).split(128):
            opt.zero_grad()
            l = loss(net(x[ix])[:, 0], y[ix], weight)
            l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            outputs = torch.cat([net(batch)[:, 0] for batch in vx.split(256)])
            vl = float(loss(outputs, vy, weight))
        log.append(vl)
        if vl < best - 1e-6:
            best, best_epoch = vl, epoch
            torch.save(net.state_dict(), out / "weights.pt")
        if epoch - best_epoch >= 7:
            break
    net.load_state_dict(torch.load(out / "weights.pt", weights_only=True))
    return net, {
        "seed": 19,
        "epochs_run": len(log),
        "selected_epoch": best_epoch,
        "validation_losses": log,
        "train_windows": len(x),
        "train_positives": int(pos),
        "validation_windows": len(vy),
        "median_train_lead_s": float(torch.quantile((y[y[:, 3] == 1, 2] / 2 + 0.5), 0.5)),
        "sha256": hashlib.sha256((out / "weights.pt").read_bytes()).hexdigest(),
    }


def forecasts(seqs, net, median_lead):
    data, anchors, keys = [], [], []
    for s in seqs:
        for i in issues(s):
            item = prefix(s.xy, i)
            if item is not None:
                x, a = item
                data.append(x)
                anchors.append(a)
                keys.append((s.key, i))
    repeat = {k: np.r_[a * SCALE, median_lead] for k, a in zip(keys, anchors, strict=True)}
    if net is None or not data:
        return repeat, {}
    with torch.no_grad():
        predictions = torch.cat(
            [net(batch)[:, 0] for batch in torch.from_numpy(np.stack(data)).split(256)]
        ).numpy()
    learned = {}
    for k, a, (dx, dy, dt, logit) in zip(keys, anchors, predictions, strict=True):
        p = np.r_[(a + np.array([dx, dy]) / 4) * SCALE, (dt / 2 + 0.5) * HORIZON / 30]
        if logit >= 0 and 0 < p[2] <= HORIZON / 30 and np.isfinite(p).all():
            learned[k] = p
    return repeat, learned


def event_rows(seqs, pred):
    result = []
    for s in seqs:
        for h in s.first_contacts:
            actual = s.xy[h]
            for warning in [12, 6]:
                i = int(h) - warning
                row = {
                    "game": s.game,
                    "clip": s.key,
                    "contact_frame": int(h + s.first),
                    "warning_frames": warning,
                }
                if not np.isfinite(actual).all():
                    row["status"] = "missing_ref"
                elif (s.key, i) not in pred:
                    row["status"] = "unissued"
                else:
                    p = pred[s.key, i]
                    row.update(
                        status="issued",
                        px=float(np.linalg.norm(p[:2] - actual)),
                        ms=float(abs(p[2] - warning / 30) * 1000),
                    )
                    row["hit"] = row["px"] <= 15 and row["ms"] <= 2000 / 30 + 1e-6
                result.append(row)
    return result


def mean(xs):
    return float(np.mean(xs)) if xs else None


def score(seqs, pred):
    rows = event_rows(seqs, pred)
    by_warning = {}
    for w in [12, 6]:
        allw = [r for r in rows if r["warning_frames"] == w]
        known = [r for r in allw if r["status"] != "missing_ref"]
        issued = [r for r in known if r["status"] == "issued"]
        by_warning[str(w)] = {
            "marked": len(allw),
            "labeled": len(known),
            "issued": len(issued),
            "joint_hits": sum(int(r["hit"]) for r in issued),
            "mean_location_px": mean([r["px"] for r in issued]),
            "mean_absolute_ms": mean([r["ms"] for r in issued]),
        }
    negatives = false_alerts = 0
    for s in seqs:
        for i in range(0, len(s.xy), 6):
            if target(s, i) is False:
                negatives += 1
                p = pred.get((s.key, i))
                false_alerts += int(p is not None and 0 < p[2] <= HORIZON / 30)
    return {
        "warnings": by_warning,
        "known_negative_ticks": negatives,
        "false_alerts": false_alerts,
    }, rows


def paired(rows1, rows2):
    pairs = [
        (a, b)
        for a, b in zip(rows1, rows2, strict=True)
        if a["status"] == b["status"] == "issued" and a["warning_frames"] == 12
    ]
    return {
        "count": len(pairs),
        **{
            f"{name}_{metric}": mean([p[j][metric] for p in pairs])
            for j, name in enumerate(("native", "candidate"))
            for metric in ("px", "ms")
        },
    }


def passes(old, new, p):
    a, b = old["warnings"]["12"], new["warnings"]["12"]
    return bool(
        p["count"]
        and b["joint_hits"] > a["joint_hits"]
        and b["issued"] >= a["issued"]
        and p["candidate_px"] <= 0.9 * p["native_px"]
        and p["candidate_ms"] <= p["native_ms"] + 10
        and new["known_negative_ticks"] > 0
        and new["false_alerts"] <= old["false_alerts"]
        and new["warnings"]["6"]["issued"] >= old["warnings"]["6"]["issued"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--replay", type=Path, default=ROOT / "build/ace-first-contact/replay")
    parser.add_argument(
        "--resources",
        type=Path,
        default=Path.home() / "Applications/RogerNet.app/Contents/Resources",
    )
    a = parser.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    protocol = json.loads(PROTOCOL.read_text())
    allseq, audit = load_release()
    parts = {
        k: [s for s in allseq if s.game in protocol[k + "_games"]]
        for k in ("train", "validation", "test")
    }
    groups = [{s.game for s in seqs} for seqs in parts.values()]
    assert sum(map(len, groups)) == len(set.union(*groups)) == 10
    native = run_native(parts["validation"] + parts["test"], a.out, a.replay, a.resources)
    net, fit = learn(parts["train"], parts["validation"], a.out)
    report = {
        "audit": audit,
        "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        "native_build": plistlib.loads((a.resources.parent / "Info.plist").read_bytes())[
            "CFBundleVersion"
        ],
        "fit": fit,
    }
    for name in ("validation", "test"):
        seqs = parts[name]
        open_candidate = name == "validation" or report["validation"]["promotion_gate_passed"]
        rep, cand = forecasts(seqs, net if open_candidate else None, fit["median_train_lead_s"])
        score0, rows0 = score(seqs, native)
        result = {
            "games": protocol[name + "_games"],
            "native": score0,
            "repeat": score(seqs, rep)[0],
            "candidate_scored": open_candidate,
        }
        write(a.out / (name + "-native-events.json"), rows0)
        if open_candidate:
            score1, rows1 = score(seqs, cand)
            pp = paired(rows0, rows1)
            result.update(
                candidate=score1, paired=pp, promotion_gate_passed=passes(score0, score1, pp)
            )
            write(a.out / (name + "-candidate-events.json"), rows1)
        result["by_game"] = {
            str(g): {
                k: score([s for s in seqs if s.game == g], p)[0]
                for k, p in (
                    [("native", native), ("candidate", cand)]
                    if open_candidate
                    else [("native", native)]
                )
            }
            for g in protocol[name + "_games"]
        }
        report[name] = result
    write(a.out / "results.json", report)
    print(
        json.dumps(
            {
                k: {n: v for n, v in report[k].items() if n != "by_game"}
                for k in ("validation", "test")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
