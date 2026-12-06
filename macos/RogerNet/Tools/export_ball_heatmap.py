# Export the causal ball heatmap to Core ML and compare its output with actual MLX predictions.
import argparse
from pathlib import Path

import coremltools as ct
import mlx.core as mx
import numpy as np
import torch

from rogernet.models.ball_heatmap import BallHeatmap, mlx_heatmap


def export(checkpoint, example, destination):
    neural = mlx_heatmap()
    neural.load_weights(str(checkpoint))
    model = BallHeatmap().eval()
    layers = mx.load(str(checkpoint))
    with torch.no_grad():
        for name, param in model.named_parameters():
            array = np.array(layers[name])
            if name.endswith("weight"):
                array = array.transpose(0, 3, 1, 2)
            param.copy_(torch.from_numpy(array.copy()))
    with np.load(example) as saved:
        frames = (
            saved["image"][:: max(1, len(saved["frame"]) // 4)][:4].astype(np.float32) / 127.5 - 1
        )
    nchw = np.ascontiguousarray(frames.transpose(0, 3, 1, 2))
    traced = torch.jit.trace(model, torch.from_numpy(nchw[:1]), check_trace=True)
    converted = ct.convert(
        traced,
        inputs=[ct.TensorType(name="movie", shape=nchw[:1].shape)],
        outputs=[ct.TensorType(name="heat", dtype=np.float32)],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS14,
        compute_precision=ct.precision.FLOAT16,
    )
    converted.short_description = (
        "A causal ball-appearance heatmap from the current image and two earlier luma differences."
    )
    converted.user_defined_metadata["input_schema"] = "rogernet.ball.yuv_motion.v1"
    reference = np.array(neural(mx.array(frames)))
    actual = np.stack([converted.predict({"movie": one[None]})["heat"][0] for one in nchw])
    selected = actual.reshape(len(actual), -1).argmax(1)
    expected = reference.reshape(len(reference), -1).argmax(1)
    # FP16 rounding can move the peak by one cell within the ball. A distant peak is a failure.
    distance = np.linalg.norm(
        np.array(np.unravel_index(selected, actual.shape[1:]))
        - np.array(np.unravel_index(expected, actual.shape[1:])),
        axis=0,
    )
    if np.max(distance) > 1.5 or not np.isfinite(actual).all():
        raise ValueError(f"Incompatible Core ML peaks, cell differences {distance}")
    converted.save(str(destination))
    print(
        "Compared on actual frames:",
        len(actual),
        "max peak distance in cells:",
        distance.max(),
        "mean absolute logit difference:",
        float(np.abs(reference - actual).mean()),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("example", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    export(args.checkpoint, args.example, args.destination)
