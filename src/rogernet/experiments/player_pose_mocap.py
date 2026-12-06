# Train the public image-space pose model exclusively from the Tennis-MoCap team's measured joint coordinates.
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rogernet.data.player_poses import plan
from rogernet.experiments.player_pose import collect, export, shape_scores, train
from rogernet.models.player_pose import HORIZONS, JOINTS, PlayerPoseTransformer
from rogernet.motion.mocap import load_all

# Existing person-disjoint fold 0 of the project's published body experiment, fixed before transfer.
PEOPLE = {
    "train": [
        "cferrero",
        "jarua",
        "jdescobar",
        "jduribe",
        "jgacosta",
        "jjmarin",
        "jpcardona",
        "jpmoreno",
        "jsgiraldo",
        "mrios",
    ],
    "val": ["astrejos", "secheverri"],
    "test": ["adorozco", "jangel", "jsguevara", "lvargas"],
}
MOCAP_JOINTS = [9, 8, 0, 11, 12, 13, 14, 15, 16, 4, 5, 6, 1, 2, 3]
PROVENANCE = "2D projections of measured Tennis-MoCap lab strokes, trained on ten players. CC BY-SA 3.0. No broadcast footage."
LICENSE = "https://creativecommons.org/licenses/by-sa/3.0/"
AUTHOR = "Juan Diego Pulgarin-Giraldo and the Tennis-MoCap contributors, https://github.com/jdpulgarin/Tennis-MoCap"


def project_windows(takes, people, training):
    features, targets, masks, scales, keys = [], [], [], [], []
    for take in takes:
        if take.player not in people:
            continue
        # Project measured displacements into plausible end views, with opposite headings for the two sides.
        xyz = take.joints[:, MOCAP_JOINTS]
        seed = int.from_bytes(hashlib.sha256(take.file.encode()).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        for side, yaw, px_per_m in [("near", 0.0, 114.0), ("far", np.pi, 59.0)]:
            angle = yaw + rng.uniform(-0.65, 0.65)
            elev = rng.uniform(0.15, 0.38)
            horizontal = np.cos(angle) * xyz[..., 1] + np.sin(angle) * xyz[..., 0]
            depth = np.cos(angle) * xyz[..., 0] - np.sin(angle) * xyz[..., 1]
            vertical = -np.cos(elev) * xyz[..., 2] - np.sin(elev) * depth
            obs = np.stack((horizontal * px_per_m / 1920, vertical * px_per_m / 1080), axis=-1)
            obs -= obs[:, [11, 14]].mean(axis=1, keepdims=True)
            scale = -obs[:, 1, 1]
            fps = round(take.fps)
            times = np.arange(fps, len(obs) - int(max(HORIZONS) * fps), fps // 5)
            times = times[scale[times] >= 0.012]
            if not len(times):
                continue
            prefix = times[:, None] + np.arange(-5, 1)[None] * (fps // 5)
            future = times[:, None] + (np.array(HORIZONS) * fps).astype(int)[None]
            base = scale[times, None, None, None]
            inp = obs[prefix] / base
            target = obs[future] / base
            visible = np.ones(inp.shape[:-1], dtype=bool)
            if training:
                # Missing-joint and frame-local noise augmentation never perturbs the measured target.
                visible = rng.uniform(size=visible.shape) >= 0.09
                inp = inp + rng.normal(0, 0.019, size=inp.shape) * np.array([0.5625, 1])
            inp = np.concatenate((inp * visible[..., None], visible[..., None]), axis=-1)
            features.append(
                inp.transpose(0, 2, 1, 3).reshape(-1, len(JOINTS), 18).astype(np.float32)
            )
            targets.append(target.astype(np.float32))
            masks.append(np.broadcast_to(visible[:, -1, None, :], target.shape[:-1]))
            scales.append(scale[times, None] * np.array([[1920, 1080]]))
            keys.extend((take.file, side, float(t / fps)) for t in times)
    return tuple(
        torch.from_numpy(np.concatenate(v)) for v in (features, targets, masks, scales)
    ), keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "export"])
    parser.add_argument("--output", type=Path, default=Path("outputs/native-model/mocap-pose"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    result = args.output / "metrics.json"
    if args.command == "export":
        model = PlayerPoseTransformer().eval()
        model.load_state_dict(torch.load(args.output / "model.pt", weights_only=True))
        samples = torch.from_numpy(np.load(args.output / "verification.npz")["inputs"])
        parity = export(
            model,
            samples,
            args.output,
            source=PROVENANCE,
            selection="Lowest masked validation loss on two held-out lab players.",
            attribution=AUTHOR,
            license_url=LICENSE,
        )
        (args.output / "parity.json").write_text(json.dumps(parity, indent=2) + "\n")
        print(parity)
        return
    takes = load_all()
    sets = {s: project_windows(takes, PEOPLE[s], s == "train") for s in ("train", "val")}
    model, epoch, curve = train(sets["train"][0], sets["val"][0])
    torch.save(model.state_dict(), args.output / "model.pt")
    sets["test"] = project_windows(takes, PEOPLE["test"], False)
    np.savez(args.output / "verification.npz", inputs=sets["test"][0][0][:8].numpy())
    report = {
        "source": PROVENANCE,
        "people": PEOPLE,
        "split_counts": {s: len(v[1]) for s, v in sets.items()},
        "best_epoch": epoch,
        "validation_loss": curve,
        "projected_lab_shape_px": {s: shape_scores(model, *sets[s]) for s in ("val", "test")},
    }
    # Freeze every parameter before evaluating transfer onto independently scanned real matches.
    scans = Path("outputs/pose-transformer/scans")
    if scans.is_dir():
        names = plan(Path("data/raw/racketvision/tennis"))["test"]
        match = collect(scans, names)
        report["external_match_shape_px"] = shape_scores(model, *match)
        report["external_match_ids"] = names
    result.write_text(json.dumps(report, indent=2) + "\n")
    print("Best epoch", epoch, "training/validation/test sizes", report["split_counts"])


if __name__ == "__main__":
    main()
