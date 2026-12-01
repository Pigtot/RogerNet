# ------------------------------------------------------------
# test_rally.py — Rally Continuation: behaviour checks (not mirrors of the code).
#
#   * the NumPy flight integrator = rogernet.physics (same equation) in free flight
#   * bounce: position continuous, v_z reverses with restitution, ball never below its radius
#   * simulated rallies pass every consistency check (contacts in reach, alternating hitters,
#     ball continuous through contacts, players within speed limits) and players are NOT clamped
#   * the state estimate and the network inputs cannot see anything after the cutoff
#   * joint best-of-K uses ONE candidate index for all agents
#   * forecast must be saved before truth; truth is bound to that exact forecast
#   * the renderer is deterministic and never changes the forecast file
#   * MLX weights give the same outputs in PyTorch
# ------------------------------------------------------------

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from rogernet.physics import BallParams, acceleration, rk4_rollout
from rogernet.rally import evaluate as ev
from rogernet.rally import features as F
from rogernet.rally import schema
from rogernet.rally.consistency import check_candidate
from rogernet.rally.dataset import JointWindowSpec, make_windows
from rogernet.rally.estimate import estimate_state
from rogernet.rally.flight import RESTITUTION, fly
from rogernet.rally.sensor import RallySensor, observe_rally
from rogernet.rally.world import WorldConfig, simulate_rally

P = BallParams()


def test_numpy_flight_matches_torch_physics():
    r0, v0 = np.array([-11.0, 0.5, 1.0]), np.array([25.0, -1.0, 6.0])
    path = fly(r0, v0, 0.5, 0.02, P, max_bounces=1, substeps=4)
    pos, _ = rk4_rollout(torch.tensor(r0, dtype=torch.float64), torch.tensor(v0, dtype=torch.float64), 0.02,
                         len(path.t) - 1, lambda v: acceleration(v, P), substeps=4)
    assert not path.events                      # still in the air after 0.5 s
    assert np.abs(path.pos - pos.numpy()).max() < 1e-9


def test_bounce_reset_and_never_below_ground():
    path = fly(np.array([0.0, 0.0, 1.5]), np.array([12.0, 0.0, -2.0]), 2.0, 0.02, P, max_bounces=2)
    b = [e for e in path.events if e["type"] == "bounce"]
    assert len(b) == 2
    vin, vout = np.array(b[0]["vel_in"]), np.array(b[0]["vel_out"])
    assert vin[2] < 0 < vout[2]
    assert np.isclose(vout[2], -RESTITUTION * vin[2])
    assert abs(b[0]["pos"][2] - P.radius_m) < 1e-12           # impact exactly when the centre is at z = r
    assert path.pos[:, 2].min() >= P.radius_m - 1e-6


@pytest.fixture(scope="module")
def rallies():
    cfg, sensor = WorldConfig(), RallySensor()
    out = []
    for i in range(25):
        r = simulate_rally(cfg, np.random.default_rng([123, i]))
        out.append((r, observe_rally(r, sensor, np.random.default_rng([123, i, 1]))))
    return out


def test_simulated_rallies_are_consistent(rallies):
    beyond_baseline = False
    for r, _ in rallies:
        flags = check_candidate(r.t, r.ball, r.players, r.events, reach_m=1.45, max_speed=7.0, max_accel=16.0)
        assert flags == [], flags
        for e in r.events:
            if e["type"] == "contact" and e["t"] > 0:
                i = int(np.argmin(np.abs(r.t - e["t"])))
                assert np.allclose(r.ball[i], e["pos"])              # ball continuous at the contact
        beyond_baseline |= any(np.abs(r.players[k][:, 0]).max() > 11.885 for k in "AB")
    assert beyond_baseline                                          # positions are never clamped to the court


def test_state_estimate_and_inputs_are_causal(rallies):
    r, obs = next((r, o) for r, o in rallies if len(r.t) > 150)
    c = 120
    est1 = estimate_state(r.t, obs, c)
    tampered = {k: v.copy() for k, v in obs.items()}
    for k in ("ball", "A", "B"):
        tampered[k][c + 1:] += 5.0                                  # change only the FUTURE
    est2 = estimate_state(r.t, tampered, c)
    assert est1.ok == est2.ok and est1.note == est2.note
    if est1.ok:
        assert np.allclose(est1.state.ball_vel, est2.state.ball_vel)
    spec = JointWindowSpec()
    w1 = make_windows([(r, obs)], np.array([0]), spec)
    w2 = make_windows([(r, tampered)], np.array([0]), spec)
    early = w1["cut"] <= c                                          # windows whose cutoff is not after c
    assert early.sum() > 0
    assert np.array_equal(F.inputs(w1, 1.0)[early], F.inputs(w2, 1.0)[early])
    assert not np.array_equal(F.inputs(w1, 1.0)[~early], F.inputs(w2, 1.0)[~early])   # the tamper is real


def test_joint_best_of_k_uses_one_index():
    # candidate 0: perfect for A, 2 m off for B and the ball (mean 1.33 m)
    # candidate 1: 3 m off for A, perfect for B and the ball (mean 1.00 m)  → joint best = 1
    W, H = 1, 4
    truth = {"fut_ball_true": np.zeros((W, H, 3)), "fut_A_true": np.zeros((W, H, 2)), "fut_B_true": np.zeros((W, H, 2))}
    pred = {"ball": np.zeros((W, 2, H, 3)), "A": np.zeros((W, 2, H, 2)), "B": np.zeros((W, 2, H, 2))}
    pred["A"][:, 1, :, 0] = 3.0
    pred["B"][:, 0, :, 0] = 2.0
    pred["ball"][:, 0, :, 0] = 2.0
    err = ev.errors(pred, truth)
    k = ev.joint_best(err, H - 1)[0]
    assert k == 1
    assert err["A"][0, k].mean() == 3.0          # A is scored with the SAME candidate (3 m) ...
    assert err["A"][0].mean(axis=1).min() == 0.0  # ... not with its own best candidate (0 m)


def test_truth_requires_saved_forecast_and_is_bound(tmp_path):
    fc = {"schema": schema.SCHEMA, "scenario_id": "t", "random_seed": 0, "cutoff_s": 1.0,
          "coordinate_frames": {}, "players": {}, "observed": {"t": [0.98, 1.0]}, "candidates": [], "model": {},
          "inputs": {}, "quantities": {}, "display_rule": "x"}
    with pytest.raises(FileNotFoundError):
        schema.save_truth(tmp_path / "truth.json", tmp_path / "forecast.json", {"t": []})
    schema.save_forecast(tmp_path / "forecast.json", fc)
    schema.save_truth(tmp_path / "truth.json", tmp_path / "forecast.json", {"t": []})
    schema.save_forecast(tmp_path / "forecast.json", {**fc, "scenario_id": "changed"})
    with pytest.raises(ValueError):
        schema.load_pair(tmp_path / "forecast.json", tmp_path / "truth.json")
    bad = {**fc, "observed": {"t": [1.0, 1.02]}}                       # a sample after the cutoff
    assert any("causality" in e for e in schema.validate(bad))


def test_demo_renderer_is_deterministic_and_read_only(tmp_path):
    from rogernet.rally import experiment, render
    out = experiment.demo(k=3, seed=0, out_root=tmp_path)
    sha = schema.sha256_of(out / "forecast.json")
    fc, tr = schema.load_pair(out / "forecast.json", out / "truth.json")
    rc = render.RenderConfig(**json.loads((out / "render_config.json").read_text()))
    a = render.render_all(fc, tmp_path / "r1", rc, tr)
    b = render.render_all(fc, tmp_path / "r2", rc, tr)
    for k in a:
        assert a[k][0].read_bytes() == b[k][0].read_bytes(), k     # PNG bytes identical
    assert schema.sha256_of(out / "forecast.json") == sha           # rendering never edits the forecast
    assert (out / "report.pdf").stat().st_size > 10_000
    for c in fc["candidates"]:
        assert c["weight"] is None                                  # procedural: unweighted


def test_mlx_weights_match_pytorch(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from mlx.utils import tree_flatten

    from rogernet.rally import nets_mlx, nets_torch
    mx.set_default_device(mx.cpu)            # MLX-GPU matmuls use reduced precision on M5 (~1e-3 rel.)
    try:
        mx.random.seed(0)
        m = nets_mlx.JointTransformer(50, 50, K=3, d=64, heads=4, layers=2, ff=128)
        np.savez(tmp_path / "w.npz", **{k: np.array(v) for k, v in tree_flatten(m.parameters())})
        t = nets_torch.JointTransformer(50, 50, K=3, d=64, heads=4, layers=2, ff=128)
        nets_torch.load_npz(t, tmp_path / "w.npz")
        x = np.random.default_rng(0).standard_normal((4, 50, 11)).astype(np.float32)
        a = [np.array(v) for v in m(mx.array(x))]
        with torch.no_grad():
            b = [v.numpy() for v in t(torch.tensor(x))]
        for p, q in zip(a, b, strict=True):
            assert np.abs(p - q).max() < 1e-4
    finally:
        mx.set_default_device(mx.gpu)
