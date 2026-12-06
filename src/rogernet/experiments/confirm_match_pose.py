# Freeze the tuned pose checkpoint, export it with existing placement, and compare on new recordings.
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch

from rogernet.experiments.finetune_match_pose import evaluate
from rogernet.experiments.player_pose import collect, export
from rogernet.experiments.pose_placement import install
from rogernet.models.player_pose import PlayerPoseTransformer


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def model(path):
    net = PlayerPoseTransformer()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


def main():
    ap = argparse.ArgumentParser(
        description="Confirm one frozen checkpoint once using new recording groups."
    )
    ap.add_argument("action", choices=("freeze", "export", "grade", "promote"))
    ap.add_argument("--run", type=Path, default=Path("runs/pose_trail_finetune/first"))
    args = ap.parse_args()
    torch.set_num_threads(2)
    run = args.run
    pick = run / "candidate.pt"
    v = json.loads((run / "validation.json").read_text())
    if not v["validation_passed"]:
        raise ValueError("The frozen validation rule did not qualify a checkpoint.")
    weight_hash = hashlib.sha256(pick.read_bytes()).hexdigest()
    if args.action == "freeze":
        freeze = run / "confirmation-freeze.json"
        if freeze.exists():
            raise ValueError("This study already has a frozen confirmation set.")
        train_info = Path("data/raw/racketvision/tennis/info/train.json")
        seen = {p.stem.split("_")[0] for p in Path("outputs/pose-transformer/scans").glob("*.json")}
        seen.update(
            name.split("_")[0]
            for name in json.loads(
                Path("outputs/pose-transformer/hold-confirm-1/ids.json").read_text()
            )
        )
        available = sorted(
            ("_".join(s) for s in json.loads(train_info.read_text()) if s[0] not in seen),
            key=lambda n: hashlib.sha256(("pose-shape-confirm-2:" + n).encode()).digest(),
        )
        names = available[:24]
        if len({n.split("_")[0] for n in names}) != 24:
            raise ValueError("Expected 24 new recording groups.")
        dump(
            freeze,
            {
                "names": names,
                "prior_groups": len(seen),
                "candidate_sha256": weight_hash,
                "epoch": v["best_epoch"],
                "rule": json.loads((run / "protocol.json").read_text())["rule"],
            },
        )
        dump(run / "names.json", names)
        dump(run / "score-list.json", {"test": names})
        return
    frozen = json.loads((run / "confirmation-freeze.json").read_text())
    if frozen["candidate_sha256"] != weight_hash:
        raise ValueError("The checkpoint has changed.")
    if args.action == "promote":
        if not json.loads((run / "result.json").read_text())["passed"]:
            raise ValueError("The tuning run missed its native confirmation gate.")
        out = Path("outputs/native-model/pose-shape-tuned")
        out.mkdir(parents=True, exist_ok=True)
        for item in (run / "bundle").iterdir():
            if item.is_dir():
                shutil.copytree(item, out / item.name, dirs_exist_ok=True)
            else:
                shutil.copy2(item, out / item.name)
        for filename in ("confirmation-freeze.json", "parity.json", "result.json"):
            shutil.copy2(run / filename, out / filename)
        return
    candidate = model(pick)
    if args.action == "export":
        val = json.loads((run / "protocol.json").read_text())["validation"]
        x = collect(Path("outputs/pose-transformer/scans"), val)[0][0]
        shape = run / "shape"
        shape.mkdir(exist_ok=True)
        parity = export(
            candidate,
            x,
            shape,
            selection="Warm-start on 144 training recording IDs; selected on 12 validation recording IDs.",
        )
        dump(run / "parity.json", parity)
        bundle = run / "bundle"
        bundle.mkdir(exist_ok=True)
        placement = json.loads(
            Path("outputs/native-model/pose-motion-context-selected/placement.json").read_text()
        )
        dump(bundle / "placement.json", placement)
        install(shape / "PlayerPoseForecast.mlpackage", bundle, placement)
        return
    scans = run / "scans"
    for name in frozen["names"]:
        raw = Path("data/raw/racketvision/tennis/videos") / (name + ".mp4")
        scan = json.loads((scans / (name + ".json")).read_text())
        if scan["sha256"] != hashlib.sha256(raw.read_bytes()).hexdigest():
            raise ValueError(f"Movie mismatch for {name}.")
    ds, keys = collect(scans, frozen["names"])
    base = evaluate(model(Path("outputs/native-model/live-pose/model.pt")), ds, keys)
    new = evaluate(candidate, ds, keys)
    ratio = new / base
    native = json.loads((run / "native.json").read_text())
    screen_ok = all(
        q["issued"] == q["priorIssued"]
        and q["joints"] == q["priorJoints"]
        and 0 < q["model"] <= 1.01 * q["previousScreen"]
        for h in native.values()
        for q in h.values()
    )
    report = {
        "groups": len(frozen["names"]),
        "shape_windows": len(keys),
        "baseline_shape_px": base.tolist(),
        "candidate_shape_px": new.tolist(),
        "three_second_ratio": float(ratio[:, 2].mean()),
        "unchanged_coverage_and_screen_gate": screen_ok,
        "passed": bool((ratio[:, 2].mean() <= 0.98) and ratio.max() <= 1.02 and screen_ok),
        "native": native,
    }
    dump(run / "result.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "native"}))


if __name__ == "__main__":
    main()
