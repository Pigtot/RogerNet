# Quiet CPU fine-tuning of the existing pose checkpoint on additional causal match windows.
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rogernet.experiments.player_pose import collect
from rogernet.models.player_pose import JOINTS, PlayerPoseTransformer


def mirror(x, y, mask):
    def other(name):
        if name.startswith("left"):
            return "right" + name[4:]
        return "left" + name[5:] if name.startswith("right") else name

    order = [JOINTS.index(other(name)) for name in JOINTS]
    x, y = x[:, order].clone(), y[:, :, order].clone()
    x[:, :, 0::3] *= -1
    y[..., 0] *= -1
    return x, y, mask[:, :, order]


@torch.no_grad()
def evaluate(model, dataset, keys):
    x, y, mask, scale = dataset
    pred = torch.cat([model(batch) for batch in x.split(192)])
    d = torch.linalg.vector_norm((pred - y) * scale[:, None, None, :], dim=-1)
    table = []
    for side in ("near", "far"):
        sel = torch.tensor([r[1] == side for r in keys])
        table.append([float(d[sel, h][mask[sel, h]].mean()) for h in range(3)])
    return np.array(table)


def main():
    p = argparse.ArgumentParser(
        description="Fine-tune the saved pose Transformer without opening a window."
    )
    p.add_argument("--output", type=Path, default=Path("runs/pose_trail_finetune/first"))
    p.add_argument("--scans", type=Path, default=Path("outputs/pose-transformer/scans"))
    p.add_argument(
        "--splits", type=Path, default=Path("outputs/pose-transformer/expanded-placement")
    )
    p.add_argument("--weights", type=Path, default=Path("outputs/native-model/live-pose/model.pt"))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(637)
    train, val = [
        json.loads((args.splits / f"{name}.json").read_text())
        for name in ("training", "validation")
    ]
    assert {m.split("_")[0] for m in train}.isdisjoint(m.split("_")[0] for m in val)
    protocol = {
        "train": train,
        "validation": val,
        "starting_weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "seed": 637,
        "maximum_epochs": 20,
        "lr": 0.00035,
        "rule": "Select lowest validation equal-side mean ratio at 3 s, provided none of six side/lead errors worsens more than 2%. Require >=2% less equal-side distance at 3 s on both validation and confirmation; native full-image mean may worsen by at most 1% per side and retain matched joints and issued counts. No test input until the validation decision is frozen.",
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print("Reading the frozen training and validation clips", flush=True)
    trainset, trainkeys = collect(args.scans, train)
    valset, valkeys = collect(args.scans, val)
    x, y, mask, scale = trainset
    scale = scale.float()
    groups = torch.tensor([k[1] == "near" for k in trainkeys])
    typical = torch.where(groups, scale[groups, 1].median(), scale[~groups, 1].median())
    model = PlayerPoseTransformer()
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    baseline = evaluate(model.eval(), valset, valkeys)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00035, weight_decay=0.015)
    best, best_epoch, log = 1.0, 0, []
    for epoch in range(1, 21):
        model.train()
        for batch in torch.randperm(len(x)).split(128):
            xx, yy, keep = x[batch], y[batch], mask[batch]
            if torch.rand(()).item() < 0.5:
                xx, yy, keep = mirror(xx, yy, keep)
            # Direct image-distance loss, normalized within side so the large near player
            # cannot dominate supervision of the smaller far player.
            norm = scale[batch] / typical[batch, None]
            d = ((model(xx) - yy) * norm[:, None, None, :]).square().sum(-1).add(0.00001).sqrt()
            per_lead = (d * keep).sum((0, 2)) / keep.sum((0, 2)).clamp_min(1)
            value = (per_lead * torch.tensor([0.2, 0.2, 0.6])).sum()
            opt.zero_grad()
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
        scores = evaluate(model.eval(), valset, valkeys)
        ratio = scores / baseline
        criterion = float(ratio[:, 2].mean())
        log.append({"epoch": epoch, "px": scores.tolist(), "three_second_ratio": criterion})
        if ratio.max() <= 1.02 and criterion < best:
            best, best_epoch = criterion, epoch
            torch.save(model.state_dict(), args.output / "candidate.pt")
        print(
            f"epoch {epoch:2d}  +3s near/far {scores[0, 2]:.2f}/{scores[1, 2]:.2f}  ratio {criterion:.5f}",
            flush=True,
        )
    out = {
        "units": "1080p body-relative joint distance in pixels",
        "side_order": ["near", "far"],
        "leads": [0.5, 1, 3],
        "train_windows": len(x),
        "validation_windows": len(valkeys),
        "previous": baseline.tolist(),
        "best_epoch": best_epoch,
        "best_ratio": best,
        "validation_passed": best <= 0.98,
        "epochs": log,
    }
    (args.output / "validation.json").write_text(json.dumps(out, indent=2) + "\n")
    print("Passed validation:", out["validation_passed"], flush=True)


if __name__ == "__main__":
    main()
