# Compare the native court camera with published matrices and manually marked centre straps.
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import mean, median

import numpy as np
from check_ace_bounces import REVISION, SOURCE

ROOT = Path(__file__).resolve().parents[2]
MARKS = ROOT / "docs/benchmarks/camera-height-marks.json"
COURTS = ROOT / "configs/match_library/court_frames.json"
CORNERS = np.array([[-4.115, -6.4], [4.115, -6.4], [-4.115, 6.4], [4.115, 6.4]])
XYZ = [[x, y, z] for z in (0, 0.914, 1.5, 3) for y in (-6, 0, 6) for x in (-3, 0, 3)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def layout(coords, size):
    return {"serviceLines": True, "corners": [{"x": x, "y": y} for x, y in coords / size]}


def vina_layout(marks):
    # This handheld view exposes the far baseline and near service line on frame zero.
    # Transform the four measured intersections to the service rectangle used by the app.
    clicks = marks["vina_court_frame0"]
    a, b = [], []
    xy = list(CORNERS.copy())
    xy[0][1] = xy[1][1] = -11.885
    for (u, v), (x, y) in zip(
        xy, clicks["far_baseline_singles_px"] + clicks["near_service_singles_px"], strict=True
    ):
        a.extend([[u, v, 1, 0, 0, 0, -u * x, -v * x], [0, 0, 0, u, v, 1, -u * y, -v * y]])
        b.extend([x, y])
    h = np.append(np.linalg.solve(a, b), 1).reshape(3, 3)
    p = np.column_stack((CORNERS, np.ones(4))) @ h.T
    return layout(p[:, :2] / p[:, 2:], np.array(marks["resolution"]))


def data():
    cases, refs = [], {}
    rng = np.random.default_rng(20261205)
    inventory = json.loads((ROOT / "data/inventory/inventory.json").read_text())
    for folder in sorted(SOURCE.glob("trajectory_*")):
        for name in ("Mint", "Mext"):
            path = folder / f"{name}.npy"
            record = inventory[str(path.relative_to(ROOT))]
            assert record["revision"] == REVISION and record["sha256"] == sha(path)
        projection = np.load(folder / "Mint.npy") @ np.load(folder / "Mext.npy")

        def image(xyz, projection=projection):
            q = np.asarray(xyz)[:, [1, 0, 2]]
            p = np.column_stack((q, np.ones(len(q)))) @ projection.T
            assert np.all(p[:, 2] > 0)
            return p[:, :2] / p[:, 2:]

        c = image(np.column_stack((CORNERS, np.zeros(4))))
        ref = image(XYZ)
        for sigma in (0, 0.5, 1.5):
            for i in range(24 if sigma else 1):
                key = f"{folder.name}/{sigma}/{i}"
                jitter = rng.normal(0, sigma, (4, 2))
                cases.append(
                    {
                        "id": key,
                        "width": 1280,
                        "height": 720,
                        "xyz": XYZ,
                        "court": layout(c + jitter, [1280, 720]),
                    }
                )
                refs[key] = (ref, sigma, folder.name)
    if len(cases) != 196:
        raise ValueError("Four fixed ACE cameras required")
    marks = json.loads(MARKS.read_text())
    layouts = json.loads(COURTS.read_text())["movies"] | {"vina": vina_layout(marks)}
    net = {}
    for row in marks["net_marks"]:
        key = row["clip"]
        if key != "vina" and layouts[key]["sha256"] != row["movie_sha256"]:
            raise ValueError("Mismatched court and strap views")
        cases.append(
            {
                "id": key,
                "width": 1920,
                "height": 1080,
                "court": layouts[key],
                "xyz": [[0, 0, 0]],
                "lift": [*row["foot_px"], marks["net_height_m"]],
            }
        )
        net[key] = row
    return cases, refs, net


def run(binary, cases, extra=()):
    rows = json.loads(
        subprocess.check_output([binary.resolve(), *extra], input=json.dumps(cases).encode())
    )
    if [r["id"] for r in rows] != [s["id"] for s in cases]:
        raise ValueError("Incomplete native output")
    return {r["id"]: r for r in rows}


def compare(before, after):
    cases, refs, net = data()
    versions = {
        n: run(
            p,
            cases,
            ["--flight-height"] if n == "before" and before.resolve() == after.resolve() else [],
        )
        for n, p in (("before", before), ("after", after))
    }
    limit = max(
        np.max(
            abs(np.array(versions["after"][k]["pixels"][:9]) - versions["before"][k]["pixels"][:9])
        )
        for k in refs
    )
    result = {
        "mark_sha256": sha(MARKS),
        "court_sha256": sha(COURTS),
        "source_revision": REVISION,
        "random_seed": 20261205,
        "maximum_floor_change_px": limit,
        "versions": {},
    }
    for name, rows in versions.items():
        cameras = []
        for sigma in (0, 0.5, 1.5):
            err = {
                key: np.linalg.norm(np.array(rows[key]["pixels"]) - v[0], axis=1)
                for key, v in refs.items()
                if v[1] == sigma
            }
            values = np.stack(list(err.values()))
            cameras.append(
                {
                    "noise_sd_px": sigma,
                    "camera_draws": len(values),
                    "floor_median_px": np.median(values[:, :9]),
                    "air_median_px": np.median(values[:, 9:]),
                    "air_p95_px": np.quantile(values[:, 9:], 0.95),
                    "air_median_by_source": {
                        source: np.median(
                            np.stack([e[9:] for k, e in err.items() if refs[k][2] == source])
                        )
                        for source in sorted({r[2] for r in refs.values()})
                    },
                }
            )
        straps = {}
        for key, row in net.items():
            q = rows[key]
            straps[key] = {
                "predicted_top_px": q["lifted"],
                "top_error_px": np.linalg.norm(np.subtract(q["lifted"], row["top_px"])),
                "floor_error_px": np.linalg.norm(np.subtract(q["pixels"][0], row["foot_px"])),
            }
        result["versions"][name] = {
            "binary_sha256": sha(before if name == "before" else after),
            "cameras": cameras,
            "straps": straps,
            "median_strap_error_px": median(s["top_error_px"] for s in straps.values()),
            "mean_strap_error_px": mean(s["top_error_px"] for s in straps.values()),
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--vina-layout", type=Path)
    args = p.parse_args()
    if args.vina_layout:
        args.vina_layout.write_text(
            json.dumps(
                {
                    "movies": {"vina": vina_layout(json.loads(MARKS.read_text()))},
                    "calibrationSeconds": {"vina": 0},
                },
                indent=2,
            )
            + "\n"
        )
    args.output.write_text(
        json.dumps(compare(args.before, args.after), indent=2, allow_nan=False) + "\n"
    )
