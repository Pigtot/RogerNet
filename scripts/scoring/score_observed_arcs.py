# Evaluate past-only arc interpolation on the original ATP, Viña and ACE coordinates.
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from check_ace_bounces import ROOT, SOURCE, digest, inputs
from score_pan_tracking import DOC, LIBRARY, VINA, WORK, read


def main(binary):
    inventory = read(ROOT / "data/inventory/inventory.json")
    clips = [("atp", p.stem, read(p), []) for p in sorted(LIBRARY.glob("*.roger.json"))]
    hits = [
        e["frame"] * 1001 / 30000 for e in read(DOC / "camera-height-marks.json")["vina_contacts"]
    ]
    clips.append(("vina", "vina", read(VINA / "vina.roger.json"), hits))
    for folder in sorted(SOURCE.glob("trajectory_*")):
        shot, ref = inputs(folder, inventory)
        clips.append(
            (
                "ace",
                folder.name,
                {"observations": shot["marks"], "cuts": [], "width": 1280, "height": 720},
                list(ref["contacts"]),
            )
        )
    examples = []
    expected = {}
    for scope, name, clip, contacts in clips:
        obs = clip["observations"]
        for i in range(1, len(obs) - 1):
            l, m, r = obs[i - 1 : i + 2]
            if (
                any(p.get("x") is None for p in [l, m, r])
                or r["t"] - l["t"] > 0.400000001
                or any(l["t"] < c <= r["t"] for c in clip["cuts"])
            ):
                continue
            if scope == "atp":
                start = max([r["t"] - 1.00001, 0] + [c for c in clip["cuts"] if c <= r["t"]])
                prefix = [p for p in obs[:i] + [r] if p["t"] >= start][-8:]
            else:
                prefix = obs[:i] + [r]
            key = f"{scope}/{name}/{i}"
            examples.append({"id": key, "time": m["t"], "marks": prefix})
            delta = min([abs(t - m["t"]) for t in contacts], default=math.inf)
            expected[key] = (
                scope,
                np.array([clip["width"], clip["height"]]),
                np.array([m["x"], m["y"]]),
                delta <= (0.0344 if scope == "vina" else 1e-8),
            )
    path = WORK / "arc-inputs.json"
    path.write_text(json.dumps(examples))
    rows = json.loads(subprocess.check_output([binary.resolve(), path]))
    assert len({r["id"] for r in rows}) == len(rows)
    result = {}
    for scope in ["atp", "vina", "ace"]:
        for near in [False, True] if scope != "atp" else [False]:
            values = []
            for r in rows:
                group, scale, pos, contact = expected[r["id"]]
                if group == scope and (not near or contact):
                    values.append(
                        [
                            float(np.linalg.norm((np.asarray(r[k]) - pos) * scale))
                            for k in ["old", "new"]
                        ]
                    )
            a = np.asarray(values)
            result[scope + ("_near" if near else "")] = {
                "count": len(a),
                "old_mean": float(a[:, 0].mean()),
                "new_mean": float(a[:, 1].mean()),
                "old_p90": float(np.percentile(a[:, 0], 90)),
                "new_p90": float(np.percentile(a[:, 1], 90)),
            }
    assert [result[k]["count"] for k in ["atp", "vina", "vina_near", "ace", "ace_near"]] == [
        109,
        109,
        4,
        126,
        4,
    ]
    passed = all(
        result[k]["new_mean"] <= result[k]["old_mean"] * ratio
        for k, ratio in [("atp", 0.98), ("vina", 0.98), ("vina_near", 1.05), ("ace", 1.05)]
    )
    return {
        "protocol": read(DOC / "observed-arc-protocol.json"),
        "binary_sha256": digest(binary),
        "inputs_sha256": digest(path),
        "passed": passed,
        "scores": result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("binary", type=Path)
    output = main(p.parse_args().binary)
    (DOC / "observed-arc-comparison.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    print(output["scores"], output["passed"])
