# Train, select and export the two-player pose transformer on disjoint real match identifiers.
import argparse
import copy
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from rogernet.data.player_poses import plan, windows
from rogernet.models.player_pose import HORIZONS, JOINTS, PlayerPoseTransformer


def collect(scans, names):
    x, y, mask, pixel_scale, keys = [], [], [], [], []
    for name in names:
        record = json.loads((scans / f"{name}.json").read_text())
        for side in ("near", "far"):
            for inp, target, visible, height, t in windows(record, side):
                if not visible.any():
                    continue
                x.append(inp)
                y.append(target)
                mask.append(visible)
                pixel_scale.append([record["width"] * height, record["height"] * height])
                keys.append((name, side, t))
    return tuple(torch.from_numpy(np.asarray(v)) for v in (x, y, mask, pixel_scale)), keys


def loss(pred, target, visible):
    diff = torch.nn.functional.smooth_l1_loss(pred, target, beta=0.08, reduction="none")
    return (diff * visible[..., None]).sum() / (2 * visible.sum()).clamp_min(1)


def train(train_set, val_set):
    torch.manual_seed(2718)
    model = PlayerPoseTransformer()
    optim = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.015)
    tx, ty, tm, _ = train_set
    vx, vy, vm, _ = val_set
    best, best_epoch = np.inf, 0
    selected, log = None, []
    for epoch in range(1, 46):
        model.train()
        for idx in torch.randperm(len(tx)).split(96):
            optim.zero_grad()
            value = loss(model(tx[idx]), ty[idx], tm[idx])
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optim.step()
        model.eval()
        with torch.no_grad():
            val = float(loss(model(vx), vy, vm))
        log.append(val)
        if val < best:
            best, best_epoch, selected = val, epoch, copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= 8:
            break
    model.load_state_dict(selected)
    return model.eval(), best_epoch, log


def shape_scores(model, ds, keys):
    x, y, mask, px = ds
    with torch.no_grad():
        pred = model(x)
    held = x[:, None, :, -3:-1]
    out = {}
    for side in ("near", "far"):
        rows = torch.tensor([k[1] == side for k in keys])
        out[side] = {}
        for i, h in enumerate(HORIZONS):
            ok = mask[rows, i]
            scores = {}
            for label, coord in (("transformer", pred[:, i]), ("last_shape", held[:, 0])):
                diff = (coord - y[:, i]) * px[:, None]
                dist = torch.linalg.vector_norm(diff[rows], dim=-1)
                scores[label] = float(dist[ok].mean())
            out[side][str(h)] = dict(
                joint_targets=int(ok.sum()), cutoffs=int(ok.any(dim=1).sum()), **scores
            )
    return out


class NativePose(torch.nn.Module):
    """Core ML's fixed single-window graph, with the trained attention block and exact GELU."""

    def __init__(self, model):
        super().__init__()
        self.net = model

    def forward(self, observations):
        net, joints, heads, depth = self.net, 15, 4, 8
        tokens = net.embed(observations) + net.identity
        block = net.block
        query, key, value = block.attn_qkv(block.ln1(tokens)).chunk(3, dim=-1)
        q = query.reshape(1, joints, heads, depth).transpose(1, 2)
        k = key.reshape(1, joints, heads, depth).transpose(1, 2)
        v = value.reshape(1, joints, heads, depth).transpose(1, 2)
        weight = torch.softmax(q @ k.transpose(-1, -2) / (8**0.5), dim=-1)
        context = (weight @ v).transpose(1, 2).reshape(1, joints, 32)
        tokens = tokens + block.attn_out(context)
        tokens = tokens + block.ff2(torch.nn.functional.gelu(block.ff1(block.ln2(tokens))))
        delta = net.readout(net.norm(tokens)).reshape(1, joints, 3, 2)
        return (observations[:, :, None, -3:-1] + delta).transpose(1, 2)


def export(
    model,
    x,
    folder,
    *,
    source="RacketVision tennis 2D player joints estimated with Apple Vision. Private study.",
    selection="Lowest masked validation Huber loss across disjoint RacketVision match IDs.",
    attribution=None,
    license_url=None,
):
    import coremltools as ct

    batch = x[:8]
    with torch.no_grad():
        reference = model(batch).numpy()
        adapter = NativePose(model).eval()
        assert np.abs(adapter(batch[:1]).numpy() - reference[:1]).max() < 1e-5
        trace = torch.jit.trace(adapter, batch[:1], check_trace=True)
    package = folder / "PlayerPoseForecast.mlpackage"
    compiled = ct.convert(
        trace,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="observations", shape=(1, 15, 18), dtype=np.float32)],
        outputs=[ct.TensorType(name="shapes", dtype=np.float32)],
        minimum_deployment_target=ct.target.macOS14,
        compute_precision=ct.precision.FLOAT32,
        compute_units=ct.ComputeUnit.CPU_ONLY,
    )
    compiled.short_description = (
        "Two-player image-space joint forecast, one visible player per call."
    )
    compiled.author = "RogerNet"
    compiled.user_defined_metadata.update(
        {
            "pose_schema": "rogernet.pose.2d.v1",
            "joint_order": ",".join(JOINTS),
            "horizons_s": "0.5,1,3",
            "training_source": source,
            "checkpoint_selection": selection,
        }
    )
    if attribution:
        compiled.user_defined_metadata["training_data_attribution"] = attribution
    if license_url:
        compiled.license = license_url
    compiled.save(str(package))
    ready = ct.models.MLModel(str(package), compute_units=ct.ComputeUnit.CPU_ONLY)
    coreml_error = max(
        float(
            np.abs(ready.predict({"observations": sample[None].numpy()})["shapes"][0] - ref).max()
        )
        for sample, ref in zip(batch, reference, strict=True)
    )
    assert coreml_error < 0.00002, coreml_error
    compiled_folder = folder / "PlayerPoseForecast.mlmodelc"
    shutil.copytree(ready.get_compiled_model_path(), compiled_folder, dirs_exist_ok=True)
    import mlx.core as mx

    from rogernet.models.mlx_player_pose import MLXPlayerPoseTransformer

    twin = MLXPlayerPoseTransformer()
    twin.load_weights([(k, mx.array(v.numpy())) for k, v in model.state_dict().items()])
    twin_error = float(np.abs(np.array(twin(mx.array(batch.numpy()))) - reference).max())
    assert twin_error < 0.00001, twin_error
    return {"torch_mlx_max_abs": twin_error, "torch_coreml_max_abs": coreml_error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "train", "export"])
    parser.add_argument("--root", type=Path, default=Path("data/raw/racketvision/tennis"))
    parser.add_argument("--data", type=Path, default=Path("outputs/pose-transformer"))
    parser.add_argument("--output", type=Path, default=Path("outputs/native-model/live-pose"))
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    groups = plan(args.root)
    if args.command == "plan":
        (args.data / "split.json").write_text(json.dumps(groups, indent=2) + "\n")
        names = [name for names in groups.values() for name in names]
        (args.data / "scan-list.json").write_text(json.dumps(names, indent=2) + "\n")
        return
    groups = json.loads((args.data / "split.json").read_text())
    assert groups == plan(args.root)
    scans = args.data / "scans"
    if args.command == "export":
        model = PlayerPoseTransformer().eval()
        model.load_state_dict(torch.load(args.output / "model.pt", weights_only=True))
        (x, *_), _ = collect(scans, groups["test"])
        results = export(model, x, args.output)
        (args.output / "parity.json").write_text(json.dumps(results, indent=2) + "\n")
        print(results)
        return
    sets = {s: collect(scans, groups[s]) for s in ("train", "val")}
    model, best, curve = train(sets["train"][0], sets["val"][0])
    torch.save(model.state_dict(), args.output / "model.pt")
    # Touch the test labels only after fixing the learned parameters and validation checkpoint.
    sets["test"] = collect(scans, groups["test"])
    result = {
        "source": "Apple Vision detections on inventoried RacketVision tennis match clips",
        "split": groups,
        "pose_scanner_sha256": hashlib.sha256(
            Path("macos/RogerNet/RogerNet/Inference/PlayerMotionScanner.swift").read_bytes()
        ).hexdigest(),
        "split_counts": {s: len(ds[1]) for s, ds in sets.items()},
        "seed": 2718,
        "best_epoch": best,
        "validation_loss": curve,
        "shape_only_px": {s: shape_scores(model, *sets[s]) for s in ("val", "test")},
    }
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {k: result[k] for k in ("best_epoch", "split_counts", "shape_only_px")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
