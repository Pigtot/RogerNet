# Fine-tune the private three-second head with translated views of real training tracks.
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from rogernet.experiments.ball_consistency import dataset, metrics
from rogernet.experiments.long_ball import RUN, SIZE, predictions, save, wrapper
from rogernet.experiments.native_v2 import checkpoint_sha

CACHE = Path("outputs/ball-rally-context")
PAIRS = Path("outputs/ball-consistency-dec5")
STABLE = Path("outputs/ball-stability-dec5")
EPOCHS = 12
SEED = 2411
RULE = "Fixed epoch 12. Compared to the private stable blend, require 2% lower +3 s mean pixel miss, same coverage, mean and p95 same-time revisions at most 2% worse, at least 90% spatial spread. Retain every other model head. Repeat the same gate on official test only after a validation pass."


def translated(rows, px, offset, velocity):
    """Model a viewport moving at a constant speed. Inputs see their own earlier times only."""
    xy = rows[..., :2] + offset[:, None] + rows[..., 3:] * velocity[:, None]
    visible = rows[..., 2:3] > 0.5
    inside = ((xy >= 0) & (xy <= 1)).all(-1, keepdim=True)
    coords = torch.where(visible, torch.where(inside, xy, 0), rows[..., :2])
    flags = torch.where(visible & ~inside, 0, rows[..., 2:3])
    shifted = torch.cat([coords, flags, rows[..., 3:]], dim=-1)
    future = px + (offset + 3 * velocity) * SIZE
    return shifted, future


def gate(old, new):
    return (
        old["issues"] == new["issues"]
        and old["visible"] == new["visible"]
        and old["all"]["count"] == new["all"]["count"]
        and new["miss"][0] <= 0.98 * old["miss"][0]
        and all(new["all"][k] <= 1.02 * old["all"][k] for k in ("mean", "p95"))
        and new["within_clip_spread"] >= 0.90 * old["within_clip_spread"]
        and np.array_equal(new["miss"][1:], old["miss"][1:])
    )


def study(out):
    out.mkdir(parents=True, exist_ok=False)
    net, base_sha = wrapper()
    frozen = STABLE / "steady.pt"
    registry = json.loads((STABLE / "freeze.json").read_text())
    if checkpoint_sha(frozen) != registry["sha"]:
        raise ValueError("Private starting checkpoint changed")
    protocol = {
        "rule": RULE,
        "seed": SEED,
        "epochs": EPOCHS,
        "lr": 0.00012,
        "incumbent_sha": registry["sha"],
        "original_sha": base_sha,
        "input": "Only normalized x/y, visibility and relative time from observed prefix.",
        "augmentation": "Half of training batches per sample in expectation. Independent uniform shifts up to 6% width / 3% height, and velocity up to 2% width / 1% height per second. Mask out-of-frame observations, train only on visible in-frame targets and at least three remaining input observations.",
        "architecture": "Unchanged private position Transformer. Fit only against the three-second target. Other endpoints stay on the released model.",
    }
    save(out / "protocol.json", protocol)
    original = copy.deepcopy(net).eval().requires_grad_(False)
    net.forecaster.load_state_dict(torch.load(frozen, weights_only=True, map_location="cpu"))
    splits = json.loads((RUN / "splits.json").read_text())

    def ready(split):
        data = dataset(CACHE, STABLE if split == "test" else PAIRS, split)
        if set(data["g"]) != set(splits[split]):
            raise ValueError("Input groups differ from registered split")
        return data

    def baseline(data):
        return data["base"] + 0.5 * (predictions(net, data["x"]) - data["base"])

    def evaluate(data, live, base):
        q = base.copy()
        q[:, 0] = 0.5 * (predictions(live, data["x"])[:, 0] + data["base"][:, 0])
        return metrics(data, q)

    train, val = ready("train"), ready("val")
    if set(train["g"]) & set(val["g"]):
        raise ValueError("Training/validation overlap")
    base = baseline(val)
    old = metrics(val, base)
    if not np.allclose(old["miss"], registry["candidate"]["miss"], rtol=0, atol=0.002):
        raise ValueError("Incumbent differs from validated private model")
    torch.manual_seed(SEED)
    live = copy.deepcopy(net).train()
    avg = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(live.parameters(), lr=protocol["lr"], weight_decay=0.01)
    x = train["x"]
    y = torch.as_tensor(train["y"][:, 0])
    active = torch.from_numpy(np.flatnonzero(train["m"][:, 0]))
    epochs = []
    for epoch in range(1, EPOCHS + 1):
        used = 0
        for ids in active[torch.randperm(len(active))].split(128):
            mask = torch.rand(len(ids), 1) < 0.5
            offset = (2 * torch.rand(len(ids), 2) - 1) * torch.tensor([0.06, 0.03]) * mask
            velocity = (2 * torch.rand(len(ids), 2) - 1) * torch.tensor([0.02, 0.01]) * mask
            view, future = translated(x[ids], y[ids], offset, velocity)
            keep = (view[..., 2] > 0.5).sum(1) >= 3
            keep &= ((future >= 0) & (future <= SIZE)).all(1)
            if not keep.any():
                continue
            valid = view[keep]
            # Fine-tune the same blend that would be used at inference.
            with torch.no_grad():
                # The cached original applies only to the unmodified image.
                anchor = original(valid)[:, 4]
            predicted = (anchor + 0.5 * (live(valid)[:, 4] - anchor)) * SIZE
            loss = (predicted - future[keep]).norm(dim=-1).mean() / 250
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(live.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for a, b in zip(avg.parameters(), live.parameters(), strict=True):
                    a.lerp_(b, 0.04)
            used += int(keep.sum())
        epochs.append({"epoch": epoch, "used": used, "validation": evaluate(val, avg, base)})
        print(epoch, epochs[-1]["validation"]["miss"][0], flush=True)
    torch.save(avg.forecaster.state_dict(), out / "candidate.pt")
    # Reconstitute the saved checkpoint before the single preselected validation decision.
    fresh = copy.deepcopy(net).eval()
    fresh.forecaster.load_state_dict(
        torch.load(out / "candidate.pt", weights_only=True, map_location="cpu")
    )
    new = evaluate(val, fresh, base)
    if new != epochs[-1]["validation"]:
        raise ValueError("Saved checkpoint did not reproduce the score")
    report = {
        "protocol": protocol,
        "candidate_sha": checkpoint_sha(out / "candidate.pt"),
        "train_groups": len(set(train["g"])),
        "train_prefixes_with_target": len(active),
        "baseline": old,
        "candidate": new,
        "passed": bool(gate(old, new)),
        "epochs": epochs,
        "official_test_opened": False,
    }
    save(out / "result.json", report)
    if report["passed"]:
        test = ready("test")
        if set(test["g"]) & (set(train["g"]) | set(val["g"])):
            raise ValueError("Test group overlap")
        base = baseline(test)
        old, new = metrics(test, base), evaluate(test, fresh, base)
        report.update(
            official_test_opened=True,
            test={"baseline": old, "candidate": new, "passed": bool(gate(old, new))},
        )
        save(out / "result.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    study(a.out)
