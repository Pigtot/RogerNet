# Check the app's real Core ML graph against PyTorch on past-only sparse observation lists.
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from rogernet.config import project_root
from rogernet.experiments.half_second import forecast_inputs
from rogernet.models.features import Normalizer
from rogernet.models.transformer import TransformerForecaster


def timing_cases():
    def case(name, cutoff, scene, rows):
        marks = [{"t": t} if x is None else {"t": t, "x": x, "y": y} for t, x, y in rows]
        return {"name": name, "cutoff": cutoff, "sceneStart": scene, "marks": marks}

    rows = [
        (2.0001, 0.2, 0.25),
        (2.15, None, None),
        (2.1601, 0.4, 0.35),
        (2.301, 0.403, 0.354),
        (2.3543, None, None),
        (2.91234, None, None),
        (np.nextafter(3.0, np.inf), 0.99, 0.99),
    ]
    yield case("irregular with trailing misses and an invisible future", 3, 0, rows)
    yield case("prefix interrupted by a cut", 3, 2.1, rows)
    yield case("zero visible", 3, 0, [(2.2, None, None)])
    yield case(
        "one visible after truncation",
        3,
        0,
        [
            (2.1, 0.2, 0.4),
            (2.2, 0.22, 0.42),
            *((2.21 + i / 12, None, None) for i in range(7)),
            (2.96, 0.25, 0.45),
        ],
    )
    yield case(
        "ten rows packed into a millisecond",
        3,
        0,
        [(2.75 + i / 10_000, 0.31 + i / 5000, 0.19 + i / 7000) for i in range(10)],
    )
    yield case(
        "rounded left boundary",
        1004,
        1001,
        [(1002.99998, 0.3, 0.5), (1002.999995, 0.5, 0.6), (1003.85, 0.6, 0.55)],
    )
    yield case(
        "visible at the scene boundary",
        1004,
        1003,
        [(1002.999997, 0.9, 0.9), (1003, 0.31, 0.71), (1004, 0.43, 0.78)],
    )
    yield case("two marks at the frame edges", 3, 0, [(2.1, 0.0, 1.0), (2.98, 1.0, 0.0)])


def expected(cases, norm, model):
    size = np.asarray(norm.image_size_px)
    windows, keep = [], []
    for i, case in enumerate(cases):
        cutoff, scene = case["cutoff"], case["sceneStart"]
        case["expectedPixels"] = None
        left = max(scene, cutoff - 1 - 1e-5)
        rows = [m for m in case["marks"] if left <= m["t"] <= cutoff][-8:]
        if cutoff - scene < 1 - 1e-5 or sum("x" in m and m["x"] is not None for m in rows) < 2:
            continue
        times = np.full(8, -1.0)
        pixels = np.full((8, 2), np.nan, dtype=np.float32)
        for j, mark in enumerate(rows, start=8 - len(rows)):
            times[j] = mark["t"] - cutoff
            if mark.get("x") is not None:
                pixels[j] = np.array([mark["x"], mark["y"]]) * size
        windows.append((times, pixels))
        keep.append(i)
    times, pixels = map(np.stack, zip(*windows, strict=True))
    mask = np.isfinite(pixels).all(axis=-1)
    # The match app has no racket marks. Use the same 15 masked channels as training.
    racket_mask = np.zeros((*mask.shape, 5), dtype=bool)
    prefix = {
        "prefix_t": times,
        "prefix_obs": pixels,
        "prefix_mask": mask,
        "prefix_racket": np.full((*racket_mask.shape, 2), np.nan),
        "prefix_racket_mask": racket_mask,
    }
    t = forecast_inputs(prefix, norm)
    with torch.inference_mode():
        delta = model(t["x"], t["mask"])[:, 0].double().numpy()
    for index, xy in zip(keep, t["anchor"].numpy() + delta * norm.target_scale, strict=True):
        cases[index]["expectedPixels"] = xy.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Native specialist .mlmodelc or .mlpackage")
    parser.add_argument(
        "run", type=Path, help="Matching baseline or fine-tuning run with normalizer.json"
    )
    parser.add_argument("--library", type=Path, help="Also test all local match movies at 8 Hz")
    args = parser.parse_args()
    model = TransformerForecaster(
        1, d_model=48, heads=4, layers=2, ff=96, dropout=0.08, input_features=24, position_dims=2
    ).eval()
    checkpoint = args.run / "candidate.pt"
    if not checkpoint.is_file():
        checkpoint = args.run / "checkpoints/transformer.pt"
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    norm = Normalizer(**json.loads((args.run / "normalizer.json").read_text()))
    assert norm.image_size_px == [1920, 1080]
    cases = list(timing_cases())
    if args.library:
        for sidecar in sorted(args.library.glob("*.roger.json")):
            track = json.loads(sidecar.read_text())
            for i in range(1, int(track["duration"] * 8)):
                cutoff = i / 8
                scene = max((t for t in track["cuts"] if t <= cutoff), default=0)
                # Include old and future marks, exposing any cutoff leakage in native code.
                cases.append(
                    {
                        "name": f"{sidecar.stem} @ {cutoff}",
                        "cutoff": cutoff,
                        "sceneStart": scene,
                        "marks": track["observations"],
                    }
                )
    torch.set_num_threads(2)
    expected(cases, norm, model)
    root = project_root() / "macos/RogerNet"
    with tempfile.TemporaryDirectory() as work:
        binary = Path(work) / "check-half-second"
        subprocess.run(
            [
                "xcrun",
                "swiftc",
                "-parse-as-library",
                "-D",
                "ROGERNET_UI_BENCHMARK",
                "-module-cache-path",
                str(Path(work) / "cache"),
                # Compile the same observation packing and camera-cut helpers as the viewer.
                *sorted((root / "RogerNet").rglob("*.swift")),
                root / "Tests/CheckHalfSecond.swift",
                "-o",
                binary,
            ],
            check=True,
        )
        subprocess.run([binary, args.model], check=True, input=json.dumps(cases).encode())


if __name__ == "__main__":
    main()
