# Export the privately validated stability blend, checking all held prefixes before publishing.
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rogernet.experiments.ball_consistency import dataset
from rogernet.experiments.ball_stability import CHOICE, RULE, passed, read
from rogernet.experiments.long_ball import RUN, SIZE, predictions, save, wrapper
from rogernet.experiments.native_export import NativeForecast, write_native_model
from rogernet.experiments.native_v2 import checkpoint_sha, restore


class Steady(nn.Module):
    def __init__(self, short, first, position, tuned):
        super().__init__()
        self.short, self.first, self.position, self.tuned = short, first, position, tuned

    def forward(self, x):
        p = self.position(x)
        tail = p[:, 4:] + 0.5 * (self.tuned(x)[:, 4:] - p[:, 4:])
        return torch.cat((self.short(x)[:, :1], self.first(x)[:, 1:2], p[:, 2:4], tail), dim=1)


def export(cache, study, dest):
    import coremltools as ct
    import mlx.core as mx

    # Read the original short network on CPU. Its independent half-second specialist
    # continues to be applied by the app exactly as for the original package.
    mx.set_default_device(mx.cpu)
    f, p, t = [read(study / name) for name in ["freeze.json", "protocol.json", "test.json"]]
    if not (
        p["choice"] == CHOICE
        and p["rule"] == RULE
        and f["protocol_sha"] == checkpoint_sha(study / "protocol.json")
        and f["sha"] == checkpoint_sha(study / "steady.pt")
        and passed(f["baseline"], f["candidate"])
        and passed(t["baseline"], t["candidate"])
    ):
        raise ValueError("An unchanged, confirmed stability choice is required")
    if dest.exists():
        raise FileExistsError(dest)
    original = Path("macos/RogerNet/Models/LongForecast.mlpackage")
    public = ct.models.MLModel(str(original), compute_units=ct.ComputeUnit.CPU_ONLY)
    sources = json.loads(public.user_defined_metadata["checkpoint_sha256"])
    short = restore(Path("runs/forecast_benchmark/20261201-130035-439228"), short=True)
    first = restore(Path("runs/m2_racketvision_long/20261201-004742-855010_seed0"))
    position = restore(RUN)
    if (
        sources != {"short": short[2], "shipped": first[2], "candidate": position[2]}
        or position[2] != p["original_sha"]
    ):
        raise ValueError("Original model provenance changed")
    tuned, norm, _ = restore(RUN)
    tuned.load_state_dict(torch.load(study / "steady.pt", map_location="cpu", weights_only=True))

    def native(state):
        return NativeForecast(state[0], state[1], SIZE.numpy())

    model = Steady(native(short), native(first), native(position), native((tuned, norm))).eval()
    d = dataset(cache, study, "test")
    x = d["x"].numpy()
    original_points = np.concatenate(
        [public.predict({"observations": b[None]})["positions"] for b in x]
    )
    reference = original_points * SIZE.numpy()
    if not np.allclose(reference[:, 4:], d["base"], atol=0.001, rtol=0):
        raise ValueError("Unexpected public package")
    net, _ = wrapper()
    net.forecaster.load_state_dict(tuned.state_dict())
    reference[:, 4:] += 0.5 * (predictions(net, d["x"]) - reference[:, 4:])
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "verified"
        write_native_model(
            model,
            x,
            reference,
            SIZE.numpy(),
            stage,
            "LongForecast",
            "RacketVision human marks",
            "transformer",
            study / "freeze.json",
            metadata={
                "per_horizon_sources": json.dumps(
                    ["v2_short", "shipped", "v2_position", "v2_position"] + ["stability_blend"] * 3
                ),
                "checkpoint_sha256": json.dumps({**sources, "stability": f["sha"]}),
            },
        )
        local = ct.models.MLModel(
            str(stage / "LongForecast.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY
        )
        result = np.concatenate([local.predict({"observations": b[None]})["positions"] for b in x])
        diff = np.abs((result[:, :4] - original_points[:, :4]) * SIZE.numpy())
        if not np.isfinite(diff).all() or diff.max() > 0.001:
            raise ValueError("Short forecasts changed")
        report = {
            "held_prefixes": len(x),
            "short_bitwise_equal": result[:, :4].tobytes() == original_points[:, :4].tobytes(),
            "max_short_diff_px": float(diff.max()),
            "max_long_diff_px": float(
                np.max(np.abs(result[:, 4:] * SIZE.numpy() - reference[:, 4:]))
            ),
            "weights_sha256": checkpoint_sha(
                stage / "LongForecast.mlpackage/Data/com.apple.CoreML/weights/weight.bin"
            ),
        }
        save(stage / "parity.json", report)
        stage.rename(dest)
        print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("outputs/ball-rally-context"))
    parser.add_argument("--study", type=Path, default=Path("outputs/ball-stability-dec5"))
    parser.add_argument(
        "--dest", type=Path, default=Path("outputs/native-model/ball-stability-selected")
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    export(args.cache, args.study, args.dest)
