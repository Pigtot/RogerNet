# Export the Mac app's body model to Core ML, with a parity fixture the Swift check replays.
#
#   BodyForecast.mlpackage   input  "history"         (1, 50, 103) float32: the last second, 50 Hz
#                            output "displacement_dm" (1, 50, 51)  float32: every joint's move
#                                                                   from its t0 position, decimetres
#   BodyForecastFixture.json three held-out windows: the raw prefix turned to a random heading
#                            (so Swift must redo the body-centred frame itself) + PyTorch's answer
# Which weights ship is declared in the config before training (app_export_fold): that fold's four
# test players never trained or chose this model, and its own held-out numbers go into the metadata.
# Usage: python -m rogernet.motion.export_coreml runs/motion_mocap_app/latest macos/RogerNet/Models

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

from rogernet.motion import mocap
from rogernet.motion import windows as W
from rogernet.skeleton.body import JOINTS

FIXTURE = Path("macos/RogerNet/Tests/BodyForecastFixture.json")
NAME = "joint-token transformer"


def _model(run: Path, cfg: dict, fold: int):
    import torch

    from rogernet.motion import nets

    spec = W.MotionWindowSpec(**cfg["window"])
    P, H, _ = spec.steps()
    kw = {k: v for k, v in cfg["models"][NAME].items() if k != "arch"}
    m = nets.PlayerJointTransformer(P, H, **kw)
    z = np.load(run / "checkpoints" / f"{NAME.replace(' ', '_')}_fold{fold}.npz")
    m.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files}, strict=True)
    return m.eval(), spec


def _turn(poses: np.ndarray, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return poses @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).T


def export(run: Path, out_dir: Path, fixture: Path = FIXTURE) -> dict:
    import coremltools as ct
    import torch

    cfg = yaml.safe_load((run / "config.yaml").read_text())
    assert cfg.get("hip_frame"), "the app model must be trained in the hip frame"
    fold = int(cfg.get("app_export_fold", 0))
    model, spec = _model(run, cfg, fold)
    P, H, _ = spec.steps()

    # --- Core ML (ML program, full float32: these are scored positions) ---
    example = torch.zeros(1, P, W.N_IN)
    # torch.export fixes every shape at batch 1 (jit.trace keeps d // heads symbolic, which
    # the Core ML converter cannot cast)
    exported = torch.export.export(model, (example,)).run_decompositions({})
    ml = ct.convert(
        exported,
        inputs=[ct.TensorType(name="history", shape=(1, P, W.N_IN), dtype=np.float32)],
        outputs=[ct.TensorType(name="displacement_dm", dtype=np.float32)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.macOS14,
    )
    folds = json.loads((run / "folds.json").read_text())
    takes = mocap.load_all()
    wt = W.hip_frame(W.make_windows(takes, folds[fold]["test"], spec))
    with torch.no_grad():  # this fold's held-out people: the numbers that describe these weights
        y_all = np.concatenate(
            [
                model(
                    torch.from_numpy(
                        W.inputs(
                            {k: v[s : s + 1024] if np.ndim(v) else v for k, v in wt.items()}, spec
                        )
                    )
                ).numpy()
                for s in range(0, len(wt["prefix"]), 1024)
            ]
        )
    err = (
        np.linalg.norm(W.to_positions(y_all, wt) - wt["future"], axis=-1).mean(-1) * 1000
    )  # (W, H) mm
    held_out = {
        f"{t:.1f}s": round(float(err[:, round(t * spec.fps) - 1].mean()), 1)
        for t in (0.2, 0.5, 1.0)
    }
    ml.short_description = (
        "RogerNet body forecast: one second of a player's 17 joints (pelvis-relative, metres, "
        "z up, body-centred at the cutoff) to the next second at 50 Hz."
    )
    ml.author = "RogerNet"
    ml.license = "Trained on Tennis-MoCap (CC BY-SA 3.0, J. D. Pulgarin et al.)"
    ml.user_defined_metadata.update(
        {
            "fps": str(spec.fps),
            "prefix_frames": str(P),
            "horizon_frames": str(H),
            "joints": ",".join(JOINTS),
            "target_scale": str(W.TARGET_SCALE),
            "fold": str(fold),
            "held_out_people": str(len(folds[fold]["test"])),
            "held_out_windows": str(len(wt["prefix"])),
            "held_out_body_error_mm": json.dumps(held_out),
            "run": run.resolve().name,
        }
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    pkg = out_dir / "BodyForecast.mlpackage"
    ml.save(str(pkg))

    # --- Parity fixture: three of this fold's held-out windows, evenly spaced ---
    idx = np.linspace(0, len(wt["prefix"]) - 1, 3).round().astype(int)
    x = W.inputs({k: v[idx] if np.ndim(v) else v for k, v in wt.items()}, spec)
    with torch.no_grad():
        y_torch = model(torch.from_numpy(x)).numpy()
    y_ml = np.stack(
        [ml.predict({"history": x[i : i + 1]})["displacement_dm"][0] for i in range(len(idx))]
    )
    rng = np.random.default_rng(0)
    cases = []
    for i, k in enumerate(idx):
        yaw = float(rng.uniform(-np.pi, np.pi))
        fut = wt["prefix"][k, -1] + y_torch[i].reshape(H, 17, 3) / W.TARGET_SCALE
        cases.append(
            {
                "heading_turn_rad": yaw,
                "history_m": np.round(_turn(wt["prefix"][k], yaw), 6).tolist(),
                "forecast_m": np.round(fut, 6).tolist(),  # body-centred frame of the cutoff
            }
        )
    fixture.parent.mkdir(parents=True, exist_ok=True)
    fixture.write_text(
        json.dumps(
            {
                "about": "Held-out Tennis-MoCap windows (CC BY-SA 3.0) and PyTorch forecasts for "
                "the Swift parity check. Joints in RogerNet order; metres; z up.",
                "joints": list(JOINTS),
                "fps": spec.fps,
                "cases": cases,
            }
        )
    )
    info = {
        "package": str(pkg),
        "fold": fold,
        "held_out_body_error_mm": held_out,
        "coreml_vs_torch_max_abs_dm": float(np.abs(y_ml - y_torch).max()),
        "fixture": str(fixture),
    }
    print(json.dumps(info, indent=1))
    return info


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
